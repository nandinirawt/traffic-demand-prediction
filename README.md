# Traffic Demand Prediction — Solution Write-Up

## Problem Summary

Predict the normalised traffic demand (a float in `[0, 1]`) for individual road segments defined by a geographic cell (geohash), a time stamp, and several infrastructure/environmental attributes.

Evaluation metric: **R² score** (higher is better).

---

## Files Delivered

| File | Description |
|------|-------------|
| `solution.py` | Standalone Python script — run to reproduce submission |
| `traffic_demand_prediction.ipynb` | Jupyter Notebook with plots and step-by-step explanation |
| `submission.csv` | Competition-ready predictions for `test.csv` |
| `requirements.txt` | Python dependencies |

---

## Dataset Overview

| Split | Rows | Columns |
|-------|------|---------|
| train | 77 299 | 11 (incl. target `demand`) |
| test  | 41 778 | 10 |

**Columns:** `Index`, `geohash`, `day`, `timestamp`, `demand` *(train only)*, `RoadType`, `NumberofLanes`, `LargeVehicles`, `Landmarks`, `Temperature`, `Weather`

**Key observations:**
- `timestamp` is in `H:MM` format with 15-minute granularity → 96 time slots/day.
- `geohash` is a 6-character precision-6 code (≈ 1.2 km² cell). All 1 249 unique codes share the prefix `qp0`, meaning the dataset covers a single metropolitan area.
- `RoadType` is heavily skewed: Residential 90%, Street 5%, Highway 5%.
- Missing values only in `Temperature` (3.2%), `Weather` (1.0%), `RoadType` (0.8%).
- `demand` is right-skewed with median ≈ 0.048 and max = 1.0.

---

## Approach

### 1. Exploratory Data Analysis

The EDA revealed three dominant demand drivers:

1. **RoadType** — Highway median demand is ~13× Residential. This is the single strongest raw feature.
2. **(geohash, time\_slot)** — Every location has a characteristic demand rhythm. Once you look up "what is the typical demand at this exact spot at this exact 15-min slot", nearly all variance is explained.
3. **NumberofLanes × RoadType** — Together they approximate road capacity.

Weather and Temperature have negligible marginal effect once spatial and infrastructure features are included.

### 2. Feature Engineering

| Feature | Rationale |
|---------|-----------|
| `hour`, `minute`, `time_slot` | Parsed from the `H:MM` string |
| `slot_sin`, `slot_cos` | Cyclic encoding — slot 95 (23:45) is adjacent to slot 0 (0:00) |
| `is_peak`, `is_evening_trough` | EDA-identified demand regimes |
| `road_rank` | Ordinal encoding: Residential=0, Street=1, Highway=2 |
| `weather_rank` | Road-condition proxy: Snowy=0 … Sunny=3 |
| `has_landmarks`, `large_veh_ok` | Binary from Yes/No and Allowed/Not Allowed |
| `lanes_x_road` | `NumberofLanes × road_rank` — road capacity index |
| `temp_missing` | Binary flag for absent Temperature measurements |
| `geo_te` | Per-geohash mean demand (target encoding, train only) |
| `geo4_te` | Per-4-char-prefix mean demand (area-level fallback) |
| **`geo_slot`** | Mean demand per (geohash, time\_slot) — correlation with target = **0.988** |
| `geo_prefix4_le`, `geo_char5_le`, `geo_char6_le` | Label-encoded geohash sub-characters |

**Leakage prevention:** All target encodings (`geo_te`, `geo4_te`, `geo_slot`) are computed from the training set only and then applied to the test set. No future information leaks into training.

**Temperature imputation:** Missing values are filled with the median of the same `(RoadType, hour)` group computed from training, with a global fallback. This is leak-free because it uses only medians, not the target.

### 3. Model Selection

Three model families were evaluated via 3-fold cross-validation:

| Model | CV R² |
|-------|-------|
| Ridge (linear baseline) | 0.980 |
| RandomForest | 0.995 |
| **ExtraTrees** | **0.995** |

**Why ExtraTrees:**  
ExtraTrees (Extremely Randomized Trees) uses random thresholds instead of optimal splits. This adds regularisation while typically being faster than Random Forests (no bootstrap sampling). With a dataset where a small number of features (`geo_slot`, `road_rank`, `lanes_x_road`) explain the overwhelming majority of variance, ExtraTrees achieves slightly lower variance across folds compared to RF and avoids overfitting to the bootstrap artifacts.

Hold-out validation R² (15% split): **0.9956**

### 4. Hyperparameter Tuning

Key findings from the manual grid search:
- `min_samples_leaf = 1` (default) performs best — the training signal is clean enough that small leaves don't cause overfitting.
- `max_features = 1.0` beats `'sqrt'` — because `geo_slot` and `road_rank` should always be in consideration; restricting to a random subset of features weakens trees unnecessarily.
- `n_estimators = 100–150` provides a good speed–accuracy trade-off; gains plateau beyond 200.

### 5. Prediction & Submission

The final model is retrained on the full training set (all 77 299 rows) using the best configuration, then used to predict the test set. Predictions are clipped to `[0, 1]` to match the target range.

---

## Reproducibility

All random states are fixed via `SEED = 42` passed to every model and the KFold splitter. Given identical data files, running `python solution.py` will produce bit-for-bit identical predictions.

---

## Requirements

```
pandas>=1.5
numpy>=1.23
scikit-learn>=1.2
matplotlib>=3.6
seaborn>=0.12
```

Install: `pip install -r requirements.txt`
