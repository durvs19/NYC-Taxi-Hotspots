"""TESTING ONLY - fake train.csv with the same columns as the Kaggle file.
    python make_fake_data.py --rows 1300000 --out fake_train.csv
"""
import argparse
import datetime as dt

import numpy as np

HOTSPOTS = [(40.758, -73.985, .010), (40.750, -73.993, .006), (40.728, -73.990, .010),
            (40.776, -73.955, .012), (40.645, -73.785, .010), (40.774, -73.872, .006),
            (40.712, -74.008, .008), (40.690, -73.985, .015), (40.800, -73.950, .015)]


def weights(hour, weekend):
    work = 1.0 if (not weekend and 7 <= hour <= 19) else 0.3
    night = 1.0 if (hour >= 21 or hour <= 3) else 0.2
    morning = 1.0 if 6 <= hour <= 10 else 0.3
    return np.array([.5 * work + .1, .4 * work + .1, .15 + .5 * night * (1.5 if weekend else 1),
                     .3 * morning + .1, .15, .12, .35 * work + .03, .05 + .2 * night * (1.5 if weekend else 1),
                     .1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1_300_000)
    ap.add_argument("--out", default="fake_train.csv")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    n = a.rows

    hour_p = np.array([5, 4, 3, 2, 1.5, 1.5, 3, 5, 6, 6, 5.5, 5.5, 6, 6, 6.5, 6.5, 6, 6.5, 8, 9, 8.5, 8, 7.5, 6.5])
    hour = rng.choice(24, n, p=hour_p / hour_p.sum())
    day = rng.integers(0, 366, n)
    minute = rng.integers(0, 60, n); second = rng.integers(0, 60, n)
    start = dt.datetime(2012, 1, 1)
    weekday_of_day = np.array([(start + dt.timedelta(days=int(d))).weekday() for d in range(366)])
    weekend = weekday_of_day[day] >= 5

    W = np.array([[weights(h, we) for h in range(24)] for we in (False, True)])
    P = W / W.sum(axis=2, keepdims=True)
    cum = np.cumsum(P[weekend.astype(int), hour], axis=1)
    which = (rng.random(n)[:, None] > cum).sum(axis=1).clip(0, len(HOTSPOTS) - 1)

    lat0 = np.array([h[0] for h in HOTSPOTS]); lon0 = np.array([h[1] for h in HOTSPOTS])
    sd = np.array([h[2] for h in HOTSPOTS])
    lat = lat0[which] + rng.normal(0, 1, n) * sd[which]
    lon = lon0[which] + rng.normal(0, 1, n) * sd[which]
    bad = rng.random(n) < 0.02
    lat[bad] = 0.0; lon[bad] = 0.0

    with open(a.out, "w") as f:
        f.write("key,fare_amount,pickup_datetime,pickup_longitude,pickup_latitude,"
                "dropoff_longitude,dropoff_latitude,passenger_count\n")
        for i in range(n):
            t = start + dt.timedelta(days=int(day[i]), hours=int(hour[i]) + 5,
                                     minutes=int(minute[i]), seconds=int(second[i]))
            f.write(f"k{i},10.0,{t:%Y-%m-%d %H:%M:%S} UTC,{lon[i]:.6f},{lat[i]:.6f},"
                    f"{lon[i]:.6f},{lat[i]:.6f},1\n")
    print(f"wrote {n:,} rows to {a.out}")


if __name__ == "__main__":
    main()