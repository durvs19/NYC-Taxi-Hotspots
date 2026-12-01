"""Step 1 - Data preparation.

Reads the Kaggle "New York City Taxi Fare Prediction" train.csv, keeps pickup coordinates and pickup time,
removes missing / invalid / outside-NYC points, converts degrees to metres, converts the UTC timestamp
to New York local hour + weekday (for the time-of-day experiment) and writes Parquet.
It also writes fixed-size subsets (1M, 2M, 5M, 10M points) used by the data-size experiment.

Usage:
    python prepare_data.py --input train.csv --out data --sizes 1000000 2000000 5000000 10000000
"""
import argparse
import math
import time

from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType

from common import get_spark, LAT0, LON0, R_EARTH, LAT_MIN, LAT_MAX, LON_MIN, LON_MAX, NYC_TZ

SCHEMA = StructType([
    StructField("key", StringType()),
    StructField("fare_amount", DoubleType()),
    StructField("pickup_datetime", StringType()),
    StructField("pickup_longitude", DoubleType()),
    StructField("pickup_latitude", DoubleType()),
    StructField("dropoff_longitude", DoubleType()),
    StructField("dropoff_latitude", DoubleType()),
    StructField("passenger_count", IntegerType()),
])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="path to train.csv")
    ap.add_argument("--out", default="data")
    ap.add_argument("--max-rows", type=int, default=0,
                    help="only read this many raw rows (0 = all). 12000000 is enough for a 10M subset.")
    ap.add_argument("--sizes", type=int, nargs="*", default=[1_000_000, 2_000_000, 5_000_000, 10_000_000])
    ap.add_argument("--partitions", type=int, default=16)
    ap.add_argument("--master", default="local[*]")
    a = ap.parse_args()

    spark = get_spark(a.master, "prepare-data")
    t0 = time.time()

    raw = spark.read.csv(a.input, header=True, schema=SCHEMA)
    if a.max_rows:
        raw = raw.limit(a.max_rows)
    raw = raw.select("pickup_datetime", "pickup_longitude", "pickup_latitude").cache()
    n_raw = raw.count()

    clean = (raw.dropna()
                .filter(F.col("pickup_latitude").between(LAT_MIN, LAT_MAX))
                .filter(F.col("pickup_longitude").between(LON_MIN, LON_MAX)))

    ts = F.to_timestamp(F.substring("pickup_datetime", 1, 19), "yyyy-MM-dd HH:mm:ss")
    local = F.from_utc_timestamp(ts, NYC_TZ)
    clean = (clean.withColumn("local_ts", local)
                  .filter(F.col("local_ts").isNotNull())
                  .withColumn("hour", F.hour("local_ts"))
                  .withColumn("dow", F.dayofweek("local_ts"))
                  .withColumn("weekend", F.col("dow").isin(1, 7).cast("int")))

    k_lon = R_EARTH * math.cos(math.radians(LAT0)) * math.pi / 180.0
    k_lat = R_EARTH * math.pi / 180.0
    clean = (clean.withColumn("x", (F.col("pickup_longitude") - LON0) * k_lon)
                  .withColumn("y", (F.col("pickup_latitude") - LAT0) * k_lat)
                  .select("x", "y", F.col("pickup_latitude").alias("lat"),
                          F.col("pickup_longitude").alias("lon"), "hour", "dow", "weekend"))

    full_path = f"{a.out}/points_all.parquet"
    clean.repartition(a.partitions).write.mode("overwrite").parquet(full_path)

    full = spark.read.parquet(full_path)
    n_clean = full.count()
    print(f"raw rows: {n_raw:,}  clean rows: {n_clean:,}  removed: {n_raw - n_clean:,} "
          f"({100 * (n_raw - n_clean) / max(n_raw, 1):.2f}%)")

    for n in a.sizes:
        if n > n_clean:
            print(f"skipping subset {n:,} (only {n_clean:,} clean points)")
            continue
        full.limit(n).repartition(a.partitions).write.mode("overwrite").parquet(f"{a.out}/points_{n}.parquet")
        print(f"wrote subset {n:,}")

    with open(f"{a.out}/prep_stats.txt", "w") as f:
        f.write(f"raw_rows,{n_raw}\nclean_rows,{n_clean}\nremoved,{n_raw - n_clean}\n")
    print(f"done in {time.time() - t0:.1f}s")
    spark.stop()


if __name__ == "__main__":
    main()