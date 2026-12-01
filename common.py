"""Shared helpers: Spark session, coordinate conversion, loading points as numpy blocks."""
import json
import math
import urllib.request

import numpy as np
from pyspark.sql import SparkSession

# Reference point (lower Manhattan) used to project lat/lon onto a flat x/y grid in metres.
LAT0, LON0 = 40.7128, -74.0060
R_EARTH = 6_371_000.0  # metres

# Rough bounding box around New York City. Anything outside is treated as bad GPS.
LAT_MIN, LAT_MAX = 40.49, 40.92
LON_MIN, LON_MAX = -74.27, -73.68

NYC_TZ = "America/New_York"
N_PARTITIONS = 16


def get_spark(master="local[*]", app="NYC-Taxi-KMeans", driver_mem="4g"):
    spark = (SparkSession.builder
             .master(master)
             .appName(app)
             .config("spark.driver.memory", driver_mem)
             .config("spark.sql.session.timeZone", "UTC")          # parse timestamps as UTC
             .config("spark.sql.files.minPartitionNum", N_PARTITIONS)
             .config("spark.sql.files.openCostInBytes", 64 * 1024)
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def xy_to_latlon(x, y):
    """Inverse of the projection in prepare_data.py (metres -> degrees)."""
    lat = LAT0 + np.degrees(np.asarray(y) / R_EARTH)
    lon = LON0 + np.degrees(np.asarray(x) / (R_EARTH * math.cos(math.radians(LAT0))))
    return lat, lon


def _rows_to_block(rows):
    arr = np.array([(r[0], r[1]) for r in rows], dtype=np.float64)
    return [arr] if len(arr) else []


def load_blocks(spark, path):
    """Read cleaned Parquet and turn every partition into ONE numpy array of shape (n, 2).

    Working on whole blocks (instead of one Python object per point) lets each worker use
    vectorised numpy, which is much faster, while the Spark logic (map -> reduceByKey) stays the same.
    """
    df = spark.read.parquet(path).select("x", "y")
    return df.rdd.mapPartitions(_rows_to_block)


def load_points(spark, path):
    """Read cleaned Parquet and return an RDD of individual (x, y) numpy arrays."""
    df = spark.read.parquet(path).select("x", "y")
    return df.rdd.map(lambda r: np.array([r.x, r.y], dtype=np.float64))


def shuffle_metrics(sc, job_group):
    """Return total shuffleWriteBytes for all stages in jobs tagged with job_group."""
    try:
        base = sc.uiWebUrl
    except Exception:
        base = "http://localhost:4040"
    app_id = sc.applicationId
    try:
        with urllib.request.urlopen(
                f"{base}/api/v1/applications/{app_id}/jobs", timeout=5) as r:
            jobs = json.load(r)
    except Exception:
        return 0
    stage_ids = []
    for job in jobs:
        if job.get("jobGroup") == job_group:
            stage_ids.extend(job.get("stageIds", []))
    total = 0
    for sid in stage_ids:
        try:
            with urllib.request.urlopen(
                    f"{base}/api/v1/applications/{app_id}/stages/{sid}", timeout=5) as r:
                data = json.load(r)
                entries = data if isinstance(data, list) else [data]
                total += sum(e.get("shuffleWriteBytes", 0) for e in entries)
        except Exception:
            pass
    return total
