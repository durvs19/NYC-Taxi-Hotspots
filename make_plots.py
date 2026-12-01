"""Step 4 - Turn results/*.csv into figures/*.png for the Results slides."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False})
BLUE = "#2563eb"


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
    labels = [f"#{r['rank']} ({float(r['lat']):.3f}, {float(r['lon']):.3f})" for r in top]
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
    for flag, col, lab in (("True", BLUE, "with cache()"), ("False", "#dc2626", "without cache()")):
        sub = [r for r in rows if r["cache"] == flag]
        plt.plot([int(r["iteration"]) for r in sub], [float(r["time_s"]) for r in sub], "o-",
                 color=col, label=lab)
    plt.xlabel("iteration"); plt.ylabel("time (s)"); plt.title("Effect of caching"); plt.legend()
    save("caching")

# 7. correctness table printed for the slide
rows = read("correctness")
if rows:
    print("\nCorrectness table:")
    for r in rows:
        print(f"  {r['method']:22s} time {r['time_s']:>7}s  WSSSE {r['wssse']}  "
              f"mean diff {r['mean_centroid_diff_m']} m  max diff {r['max_centroid_diff_m']} m")
