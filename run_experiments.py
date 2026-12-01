"""Step 3 - Run all experiments from the slides and save results to results/*.csv.

  1. correctness : ours vs MLlib (same starting centroids) vs sequential NumPy
  2. choose_k    : K = 5, 10, 20, 50 -> iterations, WSSSE (elbow), time
  3. data_size   : 1M, 2M, 5M, 10M points -> run time
  4. speedup     : 1, 2, 4, 8 cores -> speedup, efficiency
  5. caching     : with vs without cache() -> time per iteration
  6. final       : final clustering, clusters ranked by number of pickups

Usage (run everything):
    python run_experiments.py --data data --sizes 1000000 2000000 5000000 10000000 --cores 1 2 4 8
Run just one experiment:
    python run_experiments.py --data data --only speedup
"""
import argparse
import csv
import os
import time

import numpy as np

from common import get_spark, load_blocks, load_points, shuffle_metrics, xy_to_latlon, \
    nearest_landmark, time_slots
from kmeans import (init_centroids, parallel_kmeans, sequential_kmeans, mllib_kmeans,
                    centroid_difference, naive_kmeans, hourly_cluster_counts)

HERE = os.path.dirname(os.path.abspath(__file__))


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"  -> saved {path}")


def session(master):
    spark = get_spark(master)
    for m in ("common.py", "kmeans.py"):          # ship our code to the Python workers
        spark.sparkContext.addPyFile(os.path.join(HERE, m))
    return spark


def path_for(data, n):
    return f"{data}/points_{n}.parquet"


def exp_correctness(a, n):
    print(f"\n[1] correctness on {n:,} points, K={a.k}")
    spark = session(a.master); sc = spark.sparkContext
    blocks = load_blocks(spark, path_for(a.data, n))
    c0 = init_centroids(blocks, a.k, a.seed)
    ours = parallel_kmeans(sc, blocks, c0, a.max_iter, a.tol)
    ml = mllib_kmeans(blocks, c0, a.max_iter, a.tol)
    pts = np.vstack(blocks.collect())
    seq = sequential_kmeans(pts, c0, a.max_iter, a.tol)
    d_ml = centroid_difference(ours["centroids"], ml["centroids"])
    d_seq = centroid_difference(ours["centroids"], seq["centroids"])
    rows = [
        {"method": "ours (parallel RDD)", "time_s": round(ours["time"], 2), "iterations": ours["iterations"],
         "wssse": f'{ours["wssse"]:.4e}', "mean_centroid_diff_m": 0, "max_centroid_diff_m": 0},
        {"method": "Spark MLlib KMeans", "time_s": round(ml["time"], 2), "iterations": "",
         "wssse": f'{ml["wssse"]:.4e}', "mean_centroid_diff_m": round(d_ml.mean(), 3),
         "max_centroid_diff_m": round(d_ml.max(), 3)},
        {"method": "sequential NumPy", "time_s": round(seq["time"], 2), "iterations": seq["iterations"],
         "wssse": f'{seq["wssse"]:.4e}', "mean_centroid_diff_m": round(d_seq.mean(), 3),
         "max_centroid_diff_m": round(d_seq.max(), 3)},
    ]
    for r in rows: print("  ", r)
    write_csv("results/correctness.csv", rows)
    spark.stop()


def exp_choose_k(a, n):
    print(f"\n[2] choosing K on {n:,} points")
    spark = session(a.master); sc = spark.sparkContext
    blocks = load_blocks(spark, path_for(a.data, n)).cache(); blocks.count()
    rows = []
    for k in a.ks:
        c0 = init_centroids(blocks, k, a.seed)
        r = parallel_kmeans(sc, blocks, c0, a.max_iter_k, a.tol, cache=False)
        rows.append({"k": k, "iterations": r["iterations"], "wssse": r["wssse"],
                     "time_s": round(r["time"], 2)})
        print("  ", rows[-1])
    write_csv("results/choose_k.csv", rows)
    spark.stop()


def exp_data_size(a):
    print(f"\n[3] data size, fixed {a.fixed_iter} iterations, K={a.k}")
    spark = session(a.master); sc = spark.sparkContext
    rows = []
    for n in a.sizes:
        if not os.path.exists(path_for(a.data, n)):
            print(f"   missing {path_for(a.data, n)}, skipped"); continue
        blocks = load_blocks(spark, path_for(a.data, n))
        c0 = init_centroids(blocks, a.k, a.seed)
        t0 = time.time()
        r = parallel_kmeans(sc, blocks, c0, a.fixed_iter, tol=0.0)   # tol 0 -> always same #iterations
        total = time.time() - t0                                    # includes loading + caching
        rows.append({"points": n, "total_time_s": round(total, 2),
                     "iteration_time_s": round(sum(r["iter_times"]), 2),
                     "avg_time_per_iter_s": round(np.mean(r["iter_times"]), 3)})
        print("  ", rows[-1])
    write_csv("results/data_size.csv", rows)
    spark.stop()


def exp_speedup(a, n):
    print(f"\n[4] speedup on {n:,} points, fixed {a.fixed_iter} iterations")
    rows = []
    c0 = None
    for cores in a.cores:
        spark = session(f"local[{cores}]"); sc = spark.sparkContext
        blocks = load_blocks(spark, path_for(a.data, n))
        if c0 is None:
            c0 = init_centroids(blocks, a.k, a.seed)               # same start for every run
        r = parallel_kmeans(sc, blocks, c0, a.fixed_iter, tol=0.0)
        rows.append({"cores": cores, "iteration_time_s": round(sum(r["iter_times"]), 3)})
        print("  ", rows[-1])
        spark.stop()
    t1 = rows[0]["iteration_time_s"] * rows[0]["cores"]   # normalise in case list doesn't start at 1
    for r in rows:
        r["speedup"] = round(t1 / r["iteration_time_s"], 2)
        r["efficiency"] = round(r["speedup"] / r["cores"], 2)
    write_csv("results/speedup.csv", rows)


def exp_caching(a, n):
    print(f"\n[5] caching on {n:,} points, {a.fixed_iter} iterations")
    spark = session(a.master); sc = spark.sparkContext
    rows = []
    for cache in (True, False):
        blocks = load_blocks(spark, path_for(a.data, n))
        c0 = init_centroids(blocks, a.k, a.seed)
        r = parallel_kmeans(sc, blocks, c0, a.fixed_iter, tol=0.0, cache=cache)
        for i, t in enumerate(r["iter_times"], 1):
            rows.append({"cache": cache, "iteration": i, "time_s": round(t, 3)})
        print(f"   cache={cache}: avg {np.mean(r['iter_times']):.3f}s per iteration")
    write_csv("results/caching.csv", rows)
    spark.stop()


def exp_final(a, n):
    print(f"\n[6] final clustering on {n:,} points, K={a.k}")
    spark = session(a.master); sc = spark.sparkContext
    blocks = load_blocks(spark, path_for(a.data, n))
    c0 = init_centroids(blocks, a.k, a.seed)
    r = parallel_kmeans(sc, blocks, c0, a.max_iter, a.tol, verbose=True)
    lat, lon = xy_to_latlon(r["centroids"][:, 0], r["centroids"][:, 1])
    total = sum(r["counts"].values())
    rows = []
    for j in range(len(r["centroids"])):
        cnt = r["counts"].get(j, 0)
        rows.append({"cluster": j, "pickups": cnt, "share_pct": round(100 * cnt / total, 2),
                     "lat": round(float(lat[j]), 5), "lon": round(float(lon[j]), 5),
                     "x_m": round(float(r["centroids"][j, 0]), 1),
                     "y_m": round(float(r["centroids"][j, 1]), 1)})
    rows.sort(key=lambda d: -d["pickups"])
    for rank, d in enumerate(rows, 1):
        d["rank"] = rank
    write_csv("results/final_clusters.csv", rows)
    # small sample of points with their cluster, for the map
    sample = spark.read.parquet(path_for(a.data, n)).sample(False, min(1.0, 200_000 / n), a.seed) \
                  .select("x", "y", "lat", "lon").collect()
    pts = np.array([(s.x, s.y) for s in sample])
    d2 = ((pts[:, None, :] - r["centroids"][None, :, :]) ** 2).sum(2)
    lab = d2.argmin(1)
    np.savez("results/map_sample.npz", lat=np.array([s.lat for s in sample]),
             lon=np.array([s.lon for s in sample]), label=lab, c_lat=lat, c_lon=lon)
    print(f"   converged after {r['iterations']} iterations, {r['time']:.1f}s")
    spark.stop()


def exp_ablation(a):
    print(f"\n[7] shuffle ablation, K={a.k}, {a.ablation_iter} iterations")
    spark = session(a.master); sc = spark.sparkContext
    rows = []
    for n in a.ablation_sizes:
        if not os.path.exists(path_for(a.data, n)):
            print(f"   missing {path_for(a.data, n)}, skipped"); continue
        print(f"  n={n:,}")
        blocks = load_blocks(spark, path_for(a.data, n))
        points = load_points(spark, path_for(a.data, n))
        c0 = init_centroids(blocks, a.k, a.seed)

        sc.setJobGroup(f"abl_ours_{n}", "ours")
        ref = parallel_kmeans(sc, blocks, c0, a.ablation_iter, tol=0.0)
        ref_sh = shuffle_metrics(sc, f"abl_ours_{n}")
        rows.append({"n": n, "mode": "ours",
                     "iterations": ref["iterations"], "time_s": round(ref["time"], 3),
                     "wssse": f'{ref["wssse"]:.4e}', "centroid_diff_m": 0.0,
                     "shuffle_bytes_per_iter": ref_sh // a.ablation_iter})
        print(f"    ours: shuffle={ref_sh / a.ablation_iter / 1024:.1f} KB/iter")

        for mode in ("per_point_group", "per_point_reduce", "partition_python"):
            sc.setJobGroup(f"abl_{mode}_{n}", mode)
            r = naive_kmeans(sc, points, c0, mode=mode, max_iter=a.ablation_iter, tol=0.0)
            sh = shuffle_metrics(sc, f"abl_{mode}_{n}")
            diff = centroid_difference(r["centroids"], ref["centroids"])
            rows.append({"n": n, "mode": mode,
                         "iterations": r["iterations"], "time_s": round(r["time"], 3),
                         "wssse": f'{r["wssse"]:.4e}',
                         "centroid_diff_m": round(float(diff.max()), 3),
                         "shuffle_bytes_per_iter": sh // a.ablation_iter})
            print(f"    {mode}: diff={diff.max():.3f}m, "
                  f"shuffle={sh / a.ablation_iter / 1024:.1f} KB/iter")

    write_csv("results/ablation.csv", rows)
    spark.stop()


def exp_temporal(a, n):
    print(f"\n[8] temporal hotspots on {n:,} points, K={a.k}")
    spark = session(a.master); sc = spark.sparkContext

    if "hour" not in spark.read.parquet(path_for(a.data, n)).columns:
        print("   data has no 'hour' column, skipping"); spark.stop(); return

    blocks = load_blocks(spark, path_for(a.data, n))
    c0 = init_centroids(blocks, a.k, a.seed)
    G_res = parallel_kmeans(sc, blocks, c0, a.max_iter, a.tol, verbose=True)
    G = G_res["centroids"]
    G_lat, G_lon = xy_to_latlon(G[:, 0], G[:, 1])
    total_g = sum(G_res["counts"].values())
    g_rows = []
    for j in range(len(G)):
        cnt = G_res["counts"].get(j, 0)
        g_rows.append({"cluster": j, "lat": round(float(G_lat[j]), 5),
                       "lon": round(float(G_lon[j]), 5),
                       "x_m": round(float(G[j, 0]), 1), "y_m": round(float(G[j, 1]), 1),
                       "pickups": cnt, "share_pct": round(100 * cnt / total_g, 2),
                       "area": nearest_landmark(float(G_lat[j]), float(G_lon[j]))})
    write_csv("results/temporal_global_centroids.csv", g_rows)

    blocks_full = load_blocks(spark, path_for(a.data, n),
                              cols=("x", "y", "hour", "weekend")).cache()
    blocks_full.count()
    counts_arr = hourly_cluster_counts(blocks_full, G)
    blocks_full.unpersist()
    total_all = int(counts_arr.sum())
    h_rows = []
    for we in range(2):
        for h in range(24):
            for j in range(a.k):
                cnt = int(counts_arr[we, h, j])
                if cnt > 0:
                    h_rows.append({"weekend": we, "hour": h, "cluster": j,
                                   "count": cnt,
                                   "share_pct": round(100 * cnt / total_all, 4)})
    write_csv("results/temporal_hourly.csv", h_rows)

    slot_rows, centroid_rows = [], []
    for slot in time_slots():
        print(f"  slot: {slot['name']}")
        s_blocks = load_blocks(spark, path_for(a.data, n), where=slot["where"]).cache()
        s_blocks.count()

        warm = parallel_kmeans(sc, s_blocks, G.copy(), a.max_iter, a.tol, cache=False)
        cold_c0 = init_centroids(s_blocks, a.k, a.seed)
        cold = parallel_kmeans(sc, s_blocks, cold_c0, a.max_iter, a.tol, cache=False)
        s_blocks.unpersist()

        ratio = round(warm["wssse"] / cold["wssse"], 4) if cold["wssse"] > 0 else ""
        slot_rows.append({"slot": slot["name"], "start": "warm",
                          "iterations": warm["iterations"], "time_s": round(warm["time"], 3),
                          "wssse": f'{warm["wssse"]:.4e}', "wssse_ratio": ratio})
        slot_rows.append({"slot": slot["name"], "start": "cold",
                          "iterations": cold["iterations"], "time_s": round(cold["time"], 3),
                          "wssse": f'{cold["wssse"]:.4e}', "wssse_ratio": ""})

        warm_diff = centroid_difference(warm["centroids"], G)
        cold_diff = centroid_difference(cold["centroids"], G)
        for start, res, diff in (("warm", warm, warm_diff), ("cold", cold, cold_diff)):
            clat, clon = xy_to_latlon(res["centroids"][:, 0], res["centroids"][:, 1])
            total_s = sum(res["counts"].values())
            for j in range(len(G)):
                cnt = res["counts"].get(j, 0)
                centroid_rows.append({
                    "slot": slot["name"], "start": start, "cluster": j,
                    "lat": round(float(clat[j]), 5), "lon": round(float(clon[j]), 5),
                    "share_pct": round(100 * cnt / total_s, 2) if total_s > 0 else 0,
                    "drift_m": round(float(diff[j]), 1),
                })
        print(f"    warm: {warm['iterations']} iters  cold: {cold['iterations']} iters  "
              f"wssse ratio: {ratio}")

    write_csv("results/temporal_slots.csv", slot_rows)
    write_csv("results/temporal_centroids.csv", centroid_rows)

    final_path = "results/final_clusters.csv"
    if os.path.exists(final_path):
        with open(final_path) as f:
            final_rows = list(csv.DictReader(f))
        for row in final_rows:
            row["area"] = nearest_landmark(float(row["lat"]), float(row["lon"]))
        write_csv(final_path, final_rows)
        print("   updated results/final_clusters.csv with area")

    spark.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--sizes", type=int, nargs="+", default=[1_000_000, 2_000_000, 5_000_000, 10_000_000])
    ap.add_argument("--cores", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20, 50])
    ap.add_argument("--k", type=int, default=20, help="K for all other experiments")
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--max-iter-k", type=int, default=100)
    ap.add_argument("--fixed-iter", type=int, default=10, help="iterations for timing experiments")
    ap.add_argument("--tol", type=float, default=1.0, help="stop when centroids move < tol metres")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--master", default="local[*]")
    ap.add_argument("--ablation-sizes", type=int, nargs="+", dest="ablation_sizes", default=None)
    ap.add_argument("--ablation-iter", type=int, default=5, dest="ablation_iter")
    ap.add_argument("--only", choices=["correctness", "choose_k", "data_size", "speedup",
                                        "caching", "final", "ablation", "temporal"])
    a = ap.parse_args()

    available = [n for n in a.sizes if os.path.exists(path_for(a.data, n))]
    small, large = available[0], available[-1]
    mid = available[1] if len(available) > 1 else small
    if a.ablation_sizes is None:
        a.ablation_sizes = [available[0]]

    plan = {
        "correctness": lambda: exp_correctness(a, small),
        "choose_k": lambda: exp_choose_k(a, small),
        "data_size": lambda: exp_data_size(a),
        "speedup": lambda: exp_speedup(a, large),
        "caching": lambda: exp_caching(a, mid),
        "final": lambda: exp_final(a, large),
        "ablation": lambda: exp_ablation(a),
        "temporal": lambda: exp_temporal(a, large),
    }
    t0 = time.time()
    for name, fn in plan.items():
        if a.only is None or a.only == name:
            fn()
    print(f"\nall done in {time.time() - t0:.0f}s. Now run: python make_plots.py")


if __name__ == "__main__":
    main()
