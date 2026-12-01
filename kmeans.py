"""Step 2 - The K-Means implementations.

  sequential_kmeans : plain single-machine NumPy version (baseline)
  parallel_kmeans   : OUR distributed version on Spark RDDs
  mllib_kmeans      : Spark's built-in MLlib KMeans (reference for correctness + speed)
"""
import time
import numpy as np


def _nearest(points, centroids):
    """Index of nearest centroid + squared distance, using |p|^2 - 2 p.c + |c|^2 (fast, vectorised)."""
    d2 = (np.sum(points ** 2, axis=1)[:, None]
          - 2.0 * points @ centroids.T
          + np.sum(centroids ** 2, axis=1)[None, :])
    idx = np.argmin(d2, axis=1)
    return idx, np.maximum(d2[np.arange(len(points)), idx], 0.0)


def init_centroids(blocks, k, seed=42):
    """Step 1 (Initialise): pick K random pickups as starting centroids."""
    sample = blocks.flatMap(lambda b: list(b)).takeSample(False, k, seed=seed)
    return np.array(sample, dtype=np.float64)


# ---------------------------------------------------------------- sequential
def sequential_kmeans(points, centroids, max_iter=20, tol=1.0):
    c = centroids.copy()
    t0 = time.time()
    for it in range(1, max_iter + 1):
        idx, d2 = _nearest(points, c)
        new_c = c.copy()
        for j in range(len(c)):
            members = points[idx == j]
            if len(members):              # empty cluster -> keep old centroid
                new_c[j] = members.mean(axis=0)
        shift = np.max(np.linalg.norm(new_c - c, axis=1))
        c = new_c
        if shift < tol:
            break
    return {"centroids": c, "iterations": it, "time": time.time() - t0, "wssse": float(d2.sum())}


# ---------------------------------------------------------------- parallel (ours)
def _partial_sums(block, centroids, chunk=200_000):
    """MAP side, runs on a worker for ONE partition.
    Returns only K small records: (cluster_id, (sum_x, sum_y, count, sse)).
    This local pre-aggregation is why the shuffle stays tiny no matter how many points there are."""
    k = len(centroids)
    sums = np.zeros((k, 2)); counts = np.zeros(k); sse = np.zeros(k)
    for s in range(0, len(block), chunk):
        pts = block[s:s + chunk]
        idx, d2 = _nearest(pts, centroids)
        np.add.at(sums, idx, pts)
        counts += np.bincount(idx, minlength=k)
        sse += np.bincount(idx, weights=d2, minlength=k)
    return [(j, (sums[j], counts[j], sse[j])) for j in range(k) if counts[j] > 0]


def parallel_kmeans(sc, blocks, centroids, max_iter=20, tol=1.0, cache=True, verbose=False):
    """blocks: RDD where each element is a numpy array (n_i, 2) = one partition of pickup points."""
    if cache:
        blocks = blocks.cache()
        blocks.count()                    # materialise the cache before timing iterations
    c = centroids.copy()
    iter_times, shifts = [], []
    t0 = time.time()
    for it in range(1, max_iter + 1):
        ti = time.time()
        bc = sc.broadcast(c)              # send current centroids once to every executor
        stats = (blocks
                 .flatMap(lambda b: _partial_sums(b, bc.value))          # map
                 .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1], a[2] + b[2]))  # combine
                 .collectAsMap())                                          # K results to driver
        new_c = c.copy()
        for j, (s, n, _) in stats.items():
            new_c[j] = s / n              # clusters with no points keep their old centroid
        wssse = float(sum(v[2] for v in stats.values()))
        shift = float(np.max(np.linalg.norm(new_c - c, axis=1)))
        bc.unpersist()
        c = new_c
        iter_times.append(time.time() - ti); shifts.append(shift)
        if verbose:
            print(f"  iter {it:2d}: max centroid shift {shift:10.2f} m, {iter_times[-1]:.2f}s")
        if shift < tol:
            break
    counts = {j: int(v[1]) for j, v in stats.items()}
    if cache:
        blocks.unpersist()
    return {"centroids": c, "iterations": it, "time": time.time() - t0,
            "iter_times": iter_times, "shifts": shifts, "wssse": wssse, "counts": counts}


# ---------------------------------------------------------------- MLlib reference
def mllib_kmeans(blocks, centroids, max_iter=20, tol=1.0):
    """Spark MLlib KMeans started from the SAME initial centroids, so results are comparable."""
    from pyspark.mllib.clustering import KMeans, KMeansModel
    vecs = blocks.flatMap(lambda b: list(b)).cache()
    vecs.count()
    t0 = time.time()
    model = KMeans.train(vecs, k=len(centroids), maxIterations=max_iter, epsilon=tol,
                         initialModel=KMeansModel([c for c in centroids]))
    elapsed = time.time() - t0
    wssse = model.computeCost(vecs)
    vecs.unpersist()
    return {"centroids": np.array(model.clusterCenters), "time": elapsed, "wssse": float(wssse)}


def hourly_cluster_counts(blocks, centroids):
    """One pass over (x,y,hour,weekend) blocks → array shape (2, 24, K)."""
    k = len(centroids)

    def _count(block):
        pts = block[:, :2]
        hour = block[:, 2].astype(int).clip(0, 23)
        wknd = block[:, 3].astype(int).clip(0, 1)
        idx, _ = _nearest(pts, centroids)
        c = np.zeros((2, 24, k), dtype=np.int64)
        np.add.at(c, (wknd, hour, idx), 1)
        return c

    return blocks.map(_count).reduce(lambda a, b: a + b)


def naive_kmeans(sc, points, centroids, mode="per_point_reduce", max_iter=20, tol=1.0, cache=True):
    """K-Means on a point-level RDD using three aggregation strategies.

    mode: 'per_point_group'  – groupByKey (all points cross the shuffle)
          'per_point_reduce' – reduceByKey with implicit map-side combine
          'partition_python' – mapPartitions pre-agg in a plain Python loop
    """
    if cache:
        points = points.cache()
        points.count()
    c = centroids.copy()
    iter_times, shifts = [], []
    wssse = 0.0
    t0 = time.time()

    for it in range(1, max_iter + 1):
        ti = time.time()
        bc = sc.broadcast(c)

        if mode == "per_point_group":
            def _grp_map(pt):
                d2 = np.sum((bc.value - pt) ** 2, axis=1)
                j = int(np.argmin(d2))
                return (j, (float(pt[0]), float(pt[1]), float(d2[j])))

            def _grp_agg(itr):
                lst = list(itr)
                n = len(lst)
                return (np.array([sum(v[0] for v in lst) / n,
                                  sum(v[1] for v in lst) / n], dtype=np.float64),
                        sum(v[2] for v in lst))

            agg = points.map(_grp_map).groupByKey().mapValues(_grp_agg).collectAsMap()
            new_c = c.copy()
            wssse = 0.0
            for j, (mean_pt, sq) in agg.items():
                new_c[j] = mean_pt
                wssse += sq

        elif mode == "per_point_reduce":
            def _red_map(pt):
                d2 = np.sum((bc.value - pt) ** 2, axis=1)
                j = int(np.argmin(d2))
                return (j, (float(pt[0]), float(pt[1]), float(d2[j]), 1))

            agg = (points
                   .map(_red_map)
                   .reduceByKey(lambda a, b: (a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3]))
                   .collectAsMap())
            new_c = c.copy()
            wssse = 0.0
            for j, (sx, sy, sq, n) in agg.items():
                if n > 0:
                    new_c[j] = np.array([sx / n, sy / n], dtype=np.float64)
                    wssse += sq

        elif mode == "partition_python":
            def _part_agg(rows):
                sums = {}; counts = {}; sse = {}
                cents = bc.value
                for pt in rows:
                    px, py = float(pt[0]), float(pt[1])
                    best_j, best_d2 = 0, float("inf")
                    for jj in range(len(cents)):
                        dx = px - float(cents[jj, 0])
                        dy = py - float(cents[jj, 1])
                        d2 = dx * dx + dy * dy
                        if d2 < best_d2:
                            best_d2 = d2; best_j = jj
                    if best_j not in sums:
                        sums[best_j] = [0.0, 0.0]; counts[best_j] = 0; sse[best_j] = 0.0
                    sums[best_j][0] += px; sums[best_j][1] += py
                    counts[best_j] += 1; sse[best_j] += best_d2
                return [(j, (sums[j][0], sums[j][1], sse[j], counts[j])) for j in sums]

            agg = (points
                   .mapPartitions(_part_agg)
                   .reduceByKey(lambda a, b: (a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3]))
                   .collectAsMap())
            new_c = c.copy()
            wssse = 0.0
            for j, (sx, sy, sq, n) in agg.items():
                if n > 0:
                    new_c[j] = np.array([sx / n, sy / n], dtype=np.float64)
                    wssse += sq

        shift = float(np.max(np.linalg.norm(new_c - c, axis=1)))
        bc.unpersist()
        c = new_c
        iter_times.append(time.time() - ti)
        shifts.append(shift)
        if shift < tol:
            break

    if cache:
        points.unpersist()
    return {"centroids": c, "iterations": it, "time": time.time() - t0,
            "iter_times": iter_times, "shifts": shifts, "wssse": wssse}


def centroid_difference(a, b):
    """For each centroid in a, distance (m) to the closest centroid in b."""
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    return d.min(axis=1)
