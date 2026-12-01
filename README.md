# NYC Taxi Hotspots — Parallel K-Means on PySpark

Identify popular taxi pickup zones in New York City using parallel K-Means clustering on Spark RDDs. The main contribution is a block-based aggregation strategy that reduces shuffle size by ~400× compared to a naïve groupByKey implementation.

## Environment

| Component | Version |
|-----------|---------|
| Python    | 3.14.8  |
| PySpark   | 4.3.0   |
| NumPy     | 2.5.5   |
| Matplotlib| 3.11.2  |

**Machine:** Apple M4, 16 GB RAM, macOS 15. Spark runs in local mode (`local[*]`, up to 10 cores).

## Setup

```bash
python3 -m venv ~/comp4651-env
source ~/comp4651-env/bin/activate
pip install pyspark numpy matplotlib
```

## Data

Download `train.csv` from the [Kaggle NYC Taxi Fare Prediction](https://www.kaggle.com/competitions/new-york-city-taxi-fare-prediction/data) dataset (~55 M rows) and place it in the repo root.

## How to Reproduce

Run each step in order after activating the environment (`source ~/comp4651-env/bin/activate`).

**1. Prepare data**
```bash
python prepare_data.py --input train.csv --out data --max-rows 12000000 \
    --sizes 1000000 2000000 5000000 10000000
```

**2. Run all experiments**
```bash
python run_experiments.py --data data \
    --sizes 1000000 2000000 5000000 10000000 \
    --cores 1 2 4 8 --k 20
```

Or run individual experiments:
```bash
python run_experiments.py --data data --sizes 1000000 2000000 5000000 10000000 --k 20 --only correctness
python run_experiments.py --data data --sizes 1000000 2000000 5000000 10000000 --k 20 --only ablation
python run_experiments.py --data data --sizes 1000000 2000000 5000000 10000000 --k 20 --only temporal
```

**3. Generate figures**
```bash
python make_plots.py
```

Figures are saved to `figures/`. Results CSVs are saved to `results/`.

**To test with fake data (no Kaggle download needed):**
```bash
python make_fake_data.py --rows 1300000 --out fake_train.csv
python prepare_data.py --input fake_train.csv --out data_test \
    --sizes 250000 500000 1000000
python run_experiments.py --data data_test \
    --sizes 250000 500000 1000000 --k 10 --only ablation
python run_experiments.py --data data_test \
    --sizes 250000 500000 1000000 --k 10 --only temporal
python make_plots.py
```

## Reused vs Our Own Code

**Reused / standard libraries:**
- PySpark RDD API and `SparkSession` — Apache Spark (open source)
- `pyspark.mllib.clustering.KMeans` — used as a correctness and speed baseline only
- NumPy vectorised operations (`np.argmin`, `np.add.at`, `np.bincount`) — standard library usage
- Matplotlib for all plots

**Our own code (written for this project):**
- `common.py` — `load_blocks` (block-based Parquet loader), `load_points`, `shuffle_metrics` (Spark UI REST API query), `time_slots`, `LANDMARKS`, `nearest_landmark`, `latlon_to_xy`
- `kmeans.py` — `parallel_kmeans` (block-based RDD K-Means with pre-aggregation), `naive_kmeans` (three naïve aggregation modes for the ablation study), `hourly_cluster_counts`
- `prepare_data.py` — full data cleaning pipeline (coordinate projection, timezone conversion, NYC bounding-box filtering)
- `run_experiments.py` — all experiment functions (`exp_correctness`, `exp_speedup`, `exp_caching`, `exp_ablation`, `exp_temporal`, etc.)
- `make_plots.py` — all figures
- `make_fake_data.py` — synthetic data generator with time-dependent hotspot weights

The core idea — pre-aggregating K partial sums per partition on the map side so only K records (not N points) cross the shuffle — is our own design. The ablation study (`naive_kmeans` with `per_point_group`, `per_point_reduce`, `partition_python` modes) and the temporal warm-start analysis are original experiments not taken from any reference.
