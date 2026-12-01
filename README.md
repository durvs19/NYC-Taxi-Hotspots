# NYC Taxi Hotspots: Parallel K-Means on PySpark

Identify popular taxi pickup zones in New York City using parallel K-Means clustering on Spark RDDs. Our implementation converts each partition into a NumPy block and pre-aggregates K partial sums per partition on the map side. In the ablation study it is 4.9× faster per iteration than a groupByKey implementation and shuffles about 660× fewer bytes; most of the speed gain comes from vectorised NumPy processing.

## Environment

| Component  | Version |
|------------|---------|
| Python     | 3.14.8  |
| PySpark    | 4.3.0   |
| NumPy      | 2.5.5   |
| Matplotlib | 3.11.2  |

**Machine:** Apple M4 (10 cores: 4 performance + 6 efficiency), 16 GB RAM, macOS 15. Spark runs in local mode (`local[*]`).

## Setup

```bash
python3 -m venv ~/comp4651-env
source ~/comp4651-env/bin/activate
pip install pyspark numpy matplotlib
```

## Data

Download `train.csv` from the [Kaggle NYC Taxi Fare Prediction](https://www.kaggle.com/competitions/new-york-city-taxi-fare-prediction/data) dataset (~55 M rows) and place it in the repo root.

## How to Reproduce

Run each step in order after activating the environment.

**1. Prepare data** (first 6 million rows → 5,875,377 clean points, subsets of 1M, 2M and 5M)
```bash
python prepare_data.py --input train.csv --out data --max-rows 6000000 \
    --sizes 1000000 2000000 5000000
```

**2. Run all experiments** (the settings used in the report)
```bash
python run_experiments.py --data data \
    --sizes 1000000 2000000 5000000 \
    --cores 1 2 4 8 --k 10 --ks 2 5 10 15 20 \
    --ablation-sizes 1000000 --ablation-iter 3
```

Or run one experiment, e.g.:
```bash
python run_experiments.py --data data --sizes 1000000 2000000 5000000 --k 10 --only correctness
```
Experiment names: `correctness`, `choose_k`, `data_size`, `speedup`, `caching`, `final`, `ablation`, `temporal`.

**3. Generate figures**
```bash
python make_plots.py
```

Figures are saved to `figures/`. Result CSVs are saved to `results/`.

**Known issue:** `prepare_data.py` converts `pickup_datetime` from UTC to New York time, but the Kaggle timestamps appear to already be local time. The stored `hour` is therefore 4–5 hours early, and the `weekend` flag is shifted at day boundaries. The report corrects for this when interpreting the temporal results. The hour-based figures (`hourly_profile`, `lift_heatmap`, `slot_maps`, `warm_cold_iters`) still use the stored hours.

**To test with fake data (no Kaggle download needed):**
```bash
python make_fake_data.py --rows 1300000 --out fake_train.csv
python prepare_data.py --input fake_train.csv --out data_test --sizes 250000 500000 1000000
python run_experiments.py --data data_test --sizes 250000 500000 1000000 --k 10 --only ablation
python make_plots.py
```

## Reused vs Our Own Code

Reused: PySpark RDD API and SparkSession (Apache Spark), `pyspark.mllib.clustering.KMeans` as a correctness and speed baseline only, NumPy, and Matplotlib.

Written for this project: `common.py` (block-based Parquet loader, Spark UI REST query for shuffle metrics, time-slot and landmark helpers); `kmeans.py` (block-based parallel K-Means with per-partition pre-aggregation `parallel_kmeans`, the sequential baseline, the three alternative aggregation modes for the ablation study `naive_kmeans`, and `hourly_cluster_counts`); `prepare_data.py` (cleaning, bounding-box filtering, coordinate projection, timestamp features); `run_experiments.py` and `make_plots.py` (all experiments and figures); `make_fake_data.py` (synthetic test data).
