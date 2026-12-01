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
    arr = np.array([tuple(r) for r in rows], dtype=np.float64)
    return [arr] if len(arr) else []


def load_blocks(spark, path, cols=("x", "y"), where=None):
    """Read cleaned Parquet and turn every partition into ONE numpy array of shape (n, 2).

    Working on whole blocks (instead of one Python object per point) lets each worker use
    vectorised numpy, which is much faster, while the Spark logic (map -> reduceByKey) stays the same.
    """
    df = spark.read.parquet(path).select(*cols)
    if where:
        df = df.filter(where)
    return df.rdd.mapPartitions(_rows_to_block)


def latlon_to_xy(lat, lon):
    """Inverse of xy_to_latlon (degrees -> metres)."""
    x = math.radians(lon - LON0) * R_EARTH * math.cos(math.radians(LAT0))
    y = math.radians(lat - LAT0) * R_EARTH
    return x, y


LANDMARKS = {
    "Times Square":        (40.7580, -73.9855),
    "Penn Station":        (40.7506, -73.9971),
    "Grand Central":       (40.7527, -73.9772),
    "JFK Airport":         (40.6413, -73.7781),
    "LaGuardia Airport":   (40.7769, -73.8740),
    "Newark Airport":      (40.6895, -74.1745),
    "Wall Street":         (40.7074, -74.0113),
    "World Trade Center":  (40.7127, -74.0134),
    "Empire State Bldg":   (40.7484, -73.9967),
    "Rockefeller Center":  (40.7587, -73.9787),
    "Central Park":        (40.7851, -73.9683),
    "Upper East Side":     (40.7736, -73.9566),
    "Upper West Side":     (40.7870, -73.9754),
    "Harlem":              (40.8116, -73.9465),
    "East Village":        (40.7265, -73.9815),
    "West Village":        (40.7358, -74.0036),
    "SoHo":                (40.7233, -74.0030),
    "Midtown East":        (40.7549, -73.9714),
    "Chelsea":             (40.7465, -74.0014),
    "Brooklyn Heights":    (40.6960, -73.9937),
    "Williamsburg":        (40.7081, -73.9571),
    "Astoria":             (40.7721, -73.9301),
    "Flushing":            (40.7675, -73.8330),
    "Staten Island Ferry": (40.6437, -74.0736),
}


def nearest_landmark(lat, lon):
    best, best_d = None, float("inf")
    for name, (la, lo) in LANDMARKS.items():
        d = (lat - la) ** 2 + (lon - lo) ** 2
        if d < best_d:
            best_d = d; best = name
    return best


def time_slots():
    periods = [
        ("night",     "hour BETWEEN 0 AND 5"),
        ("morning",   "hour BETWEEN 6 AND 11"),
        ("afternoon", "hour BETWEEN 12 AND 17"),
        ("evening",   "hour BETWEEN 18 AND 23"),
    ]
    slots = []
    for day, day_filter in (("weekday", "weekend = 0"), ("weekend", "weekend = 1")):
        for period, time_filter in periods:
            slots.append({"name": f"{day}_{period}",
                          "where": f"{day_filter} AND {time_filter}"})
    return slots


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
