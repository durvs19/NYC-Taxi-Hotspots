"""TESTING ONLY - creates a fake train.csv with the same columns as the Kaggle file,
so you can check the whole pipeline runs before downloading the real 5.5 GB dataset.
    python make_fake_data.py --rows 1200000 --out fake_train.csv
"""
import argparse
import numpy as np

HOTSPOTS = [(40.758, -73.985, .010, .5), (40.750, -73.993, .006, .4), (40.728, -73.995, .010, .4),
            (40.776, -73.955, .012, .4), (40.645, -73.785, .010, .15), (40.774, -73.872, .006, .12),
            (40.712, -74.008, .008, .3), (40.690, -73.985, .015, .1), (40.800, -73.950, .015, .1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1_200_000)
    ap.add_argument("--out", default="fake_train.csv")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    w = np.array([h[3] for h in HOTSPOTS]); w /= w.sum()
    which = rng.choice(len(HOTSPOTS), a.rows, p=w)
    lat = np.array([h[0] for h in HOTSPOTS])[which] + rng.normal(0, 1, a.rows) * np.array([h[2] for h in HOTSPOTS])[which]
    lon = np.array([h[1] for h in HOTSPOTS])[which] + rng.normal(0, 1, a.rows) * np.array([h[2] for h in HOTSPOTS])[which]
    bad = rng.random(a.rows) < 0.02          # 2% zero / garbage coordinates, like the real data
    lat[bad] = 0.0; lon[bad] = 0.0
    with open(a.out, "w") as f:
        f.write("key,fare_amount,pickup_datetime,pickup_longitude,pickup_latitude,"
                "dropoff_longitude,dropoff_latitude,passenger_count\n")
        for i in range(a.rows):
            f.write(f"k{i},10.0,2012-01-01 00:00:00 UTC,{lon[i]:.6f},{lat[i]:.6f},{lon[i]:.6f},{lat[i]:.6f},1\n")
    print(f"wrote {a.rows:,} rows to {a.out}")


if __name__ == "__main__":
    main()
