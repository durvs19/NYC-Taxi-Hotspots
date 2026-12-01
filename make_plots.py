"""Step 4 - Turn results/*.csv into figures/*.png for the Results slides."""
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False})
BLUE = "#2563eb"
RED  = "#dc2626"


def read(name):
    p = f"results/{name}.csv"
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return list(csv.DictReader(f))


def save(name):
    plt.tight_layout(); plt.savefig(f"figures/{name}.png"); plt.close()
    print(f"saved figures/{name}.png")


# 1. cluster map
if os.path.exists("results/map_sample.npz"):
    m = np.load("results/map_sample.npz")
    plt.figure(figsize=(7, 7))
    plt.scatter(m["lon"], m["lat"], c=m["label"], s=0.3, cmap="tab20", alpha=0.5)
    plt.scatter(m["c_lon"], m["c_lat"], c="black", marker="x", s=60, linewidths=2, label="centroids")
    plt.xlabel("longitude"); plt.ylabel("latitude"); plt.legend(loc="upper left")
    plt.title("NYC taxi pickup clusters (parallel K-Means)")
    plt.gca().set_aspect(1 / np.cos(np.radians(40.71)))
    save("cluster_map")

# 2. top clusters by pickups
rows = read("final_clusters")
if rows:
    top = rows[:10]
    labels = []
    for r in top:
        area = r.get("area", "")
        labels.append(f"#{r['rank']} {area}" if area
                      else f"#{r['rank']} ({float(r['lat']):.3f}, {float(r['lon']):.3f})")
    plt.figure(figsize=(8, 5))
    plt.barh(labels[::-1], [float(r["share_pct"]) for r in top][::-1], color=BLUE)
    plt.xlabel("% of all pickups"); plt.title("Top 10 pickup hotspots")
    save("top_clusters")

# 3. data size
rows = read("data_size")
if rows:
    x = [int(r["points"]) / 1e6 for r in rows]
    plt.figure(figsize=(6, 4))
    plt.plot(x, [float(r["iteration_time_s"]) for r in rows], "o-", color=BLUE)
    plt.xlabel("points (millions)"); plt.ylabel("time for 10 iterations (s)")
    plt.title("Run time vs data size")
    save("data_size")

# 4. speedup
rows = read("speedup")
if rows:
    c = [int(r["cores"]) for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(c, [float(r["speedup"]) for r in rows], "o-", color=BLUE, label="measured")
    ax[0].plot(c, c, "--", color="grey", label="ideal (linear)")
    ax[0].set_xlabel("cores"); ax[0].set_ylabel("speedup"); ax[0].set_title("Speedup"); ax[0].legend()
    ax[1].bar([str(v) for v in c], [float(r["efficiency"]) for r in rows], color=BLUE)
    ax[1].axhline(1, ls="--", color="grey"); ax[1].set_ylim(0, 1.2)
    ax[1].set_xlabel("cores"); ax[1].set_ylabel("efficiency"); ax[1].set_title("Parallel efficiency")
    save("speedup")

# 5. choosing K (elbow)
rows = read("choose_k")
if rows:
    k = [int(r["k"]) for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(k, [float(r["wssse"]) for r in rows], "o-", color=BLUE)
    ax[0].set_xlabel("K"); ax[0].set_ylabel("WSSSE (m²)"); ax[0].set_title("Elbow method")
    ax[1].bar([str(v) for v in k], [int(r["iterations"]) for r in rows], color=BLUE)
    ax[1].set_xlabel("K"); ax[1].set_ylabel("iterations to converge"); ax[1].set_title("Iterations vs K")
    save("choose_k")

# 6. caching
rows = read("caching")
if rows:
    plt.figure(figsize=(6, 4))
    for flag, col, lab in (("True", BLUE, "with cache()"), ("False", RED, "without cache()")):
        sub = [r for r in rows if r["cache"] == flag]
        plt.plot([int(r["iteration"]) for r in sub], [float(r["time_s"]) for r in sub], "o-",
                 color=col, label=lab)
    plt.xlabel("iteration"); plt.ylabel("time (s)"); plt.title("Effect of caching"); plt.legend()
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    save("caching")

# 7. correctness table printed for the slide
rows = read("correctness")
if rows:
    print("\nCorrectness table:")
    for r in rows:
        print(f"  {r['method']:22s} time {r['time_s']:>7}s  WSSSE {r['wssse']}  "
              f"mean diff {r['mean_centroid_diff_m']} m  max diff {r['max_centroid_diff_m']} m")

# 8. ablation
rows = read("ablation")
if rows:
    MODE_LABELS = {"ours": "block numpy\n(ours)", "per_point_group": "groupByKey",
                   "per_point_reduce": "reduceByKey", "partition_python": "mapPartitions\n(Python)"}
    n = max(int(r["n"]) for r in rows)
    sub = [r for r in rows if int(r["n"]) == n]
    labels = [MODE_LABELS.get(r["mode"], r["mode"]) for r in sub]
    times = [float(r["time_s"]) / max(int(r["iterations"]), 1) for r in sub]
    shuffle = [max(int(r["shuffle_bytes_per_iter"]), 1) for r in sub]
    colors = [RED if r["mode"] == "per_point_group" else BLUE for r in sub]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.bar(labels, times, color=colors)
    ax1.set_ylabel("seconds"); ax1.set_title("Time per iteration")
    ax2.bar(labels, shuffle, color=colors, log=True)
    ax2.set_ylabel("bytes (log scale)"); ax2.set_title("Shuffle bytes per iteration")
    save("ablation")

# 9. hourly pickup profile
rows = read("temporal_hourly")
if rows:
    by_hour = defaultdict(lambda: defaultdict(int))
    for r in rows:
        by_hour[int(r["weekend"])][int(r["hour"])] += int(r["count"])
    hours = list(range(24))
    plt.figure(figsize=(8, 4))
    plt.plot(hours, [by_hour[0][h] for h in hours], "o-", color=BLUE, label="Weekday")
    plt.plot(hours, [by_hour[1][h] for h in hours], "s-", color=RED, label="Weekend")
    plt.xlabel("Hour of day (NYC local time)"); plt.ylabel("Total pickups")
    plt.title("Pickup volume by hour"); plt.xticks(range(0, 24, 2)); plt.legend()
    save("hourly_profile")

# 10. cluster × hour lift heatmap
rows = read("temporal_hourly")
if rows:
    k = max(int(r["cluster"]) for r in rows) + 1
    C = np.zeros((2, 24, k))
    for r in rows:
        C[int(r["weekend"]), int(r["hour"]), int(r["cluster"])] = int(r["count"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for we, ax, title in ((0, axes[0], "Weekday"), (1, axes[1], "Weekend")):
        overall = C[we].sum(axis=0) / max(C[we].sum(), 1)
        hour_total = C[we].sum(axis=1, keepdims=True)
        share_in_hour = C[we] / np.maximum(hour_total, 1)
        lift = share_in_hour / np.maximum(overall[np.newaxis, :], 1e-9)
        norm = mcolors.TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=max(float(lift.max()), 1.5))
        im = ax.imshow(lift.T, aspect="auto", cmap="RdBu_r", norm=norm, origin="lower")
        ax.set_xlabel("Hour of day"); ax.set_ylabel("Cluster")
        ax.set_title(f"{title} — cluster activity lift")
        ax.set_xticks(range(0, 24, 2)); ax.set_xticklabels(range(0, 24, 2))
        plt.colorbar(im, ax=ax, label="lift (1 = average)")
    save("lift_heatmap")

# 11. slot centroid small-multiple maps (2 rows × 4 cols)
rows = read("temporal_centroids")
if rows:
    g_rows = read("temporal_global_centroids") or []
    warm = [r for r in rows if r["start"] == "warm"]
    slots = ["weekday_night", "weekday_morning", "weekday_afternoon", "weekday_evening",
             "weekend_night", "weekend_morning", "weekend_afternoon", "weekend_evening"]
    by_slot = {s: [r for r in warm if r["slot"] == s] for s in slots}
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for i, slot in enumerate(slots):
        ax = axes[i // 4][i % 4]
        data = by_slot[slot]
        if data:
            ax.scatter([float(r["lon"]) for r in data], [float(r["lat"]) for r in data],
                       s=[float(r["share_pct"]) * 10 for r in data], color=BLUE, alpha=0.7)
        if g_rows:
            ax.scatter([float(r["lon"]) for r in g_rows], [float(r["lat"]) for r in g_rows],
                       marker="x", color="grey", s=30, linewidths=1)
        ax.set_title(slot.replace("_", "\n"), fontsize=9)
        ax.set_xlim(-74.05, -73.75); ax.set_ylim(40.60, 40.85)
        ax.set_aspect(1 / np.cos(np.radians(40.71)))
        ax.tick_params(labelsize=7)
    save("slot_maps")

# 12. warm vs cold iterations per slot
rows = read("temporal_slots")
if rows:
    seen = {}
    for r in rows:
        seen.setdefault(r["slot"], {})[r["start"]] = int(r["iterations"])
    slot_names = list(seen.keys())
    x = np.arange(len(slot_names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - w/2, [seen[s].get("warm", 0) for s in slot_names], w,
           label="Warm start (from G)", color=BLUE)
    ax.bar(x + w/2, [seen[s].get("cold", 0) for s in slot_names], w,
           label="Cold start (random)", color=RED)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", "\n") for s in slot_names], fontsize=9)
    ax.set_ylabel("Iterations to converge")
    ax.set_title("Warm vs cold start iterations per time slot")
    ax.legend()
    save("warm_cold_iters")
