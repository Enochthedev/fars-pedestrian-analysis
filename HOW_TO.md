# Project Documentation: California Pedestrian Crash Analysis

**Target Audience:** Thesis Owner / Supervisor
**Prerequisites:** Basic familiarity with Python. No recent coding experience is required to view results.

---

## Package Overview

Your project folder contains the following structure. If you are only interested in the final numbers, focus entirely on the `outputs/` folder.

```
Data analysis of car accident/
├── src/                    ← Data pipeline codebase (7 Python scripts)
├── outputs/                ← Final results and deliverables
│   ├── california_pedestrian_crashes.csv   ← Master CA dataset
│   ├── accident_table.csv                   ← Crash-level data (USA)
│   ├── person_table.csv                     ← Pedestrian data (USA)
│   ├── vehicle_table.csv                    ← Striking vehicle data (USA)
│   ├── rankings_state.csv                   ← Fatality rankings by state
│   ├── rankings_county.csv                  ← Fatality rankings by county
│   ├── rankings_city.csv                    ← Fatality rankings by city
│   ├── pattern_summary.csv                  ← Pattern lift metrics
│   ├── model_metrics.txt                    ← ML model accuracy scores
│   ├── california_verification_report.txt   ← 5-hypothesis check for CA
│   └── figures/                             ← PNG charts for presentations
├── README.md               ← Technical overview
├── HOW_TO.md               ← This document
└── requirements.txt        ← Python package dependencies
```

If you only want to **look at results**, open the files in `outputs/`. No code needed. Excel or Numbers will open any of the CSV files.

If you want to **re-run or modify** the analysis, follow the setup section below.

---

## 1. Quick Start: Viewing Results (No Coding Required)

Every file in the `outputs/` directory can be opened with standard software (Excel, Numbers, or any image viewer).

### Recommended Viewing Order

1. **`outputs/california_verification_report.txt`** — Start here. This 1-page summary verifies whether the California data supports your five core hypotheses (night driving, non-intersections, large vehicles, speed, and gender).

2. **`outputs/rankings_state.csv`** — Open in Excel/Numbers. Sort by `ped_fatalities` for raw counts, or `rate_per_100k_per_year` for per-capita severity.

3. **`outputs/california_pedestrian_crashes.csv`** — The master dataset (6,835 rows, 66 columns). It contains one row per pedestrian involved in a fatal CA crash from 2018-2023.

4. **`outputs/figures/`** — Presentation-ready visual assets:
   - **Rankings:** `state_ranking_count.png`, `state_ranking_rate.png`
   - **CA Conditions:** `ca_lighting.png`, `ca_intersection.png`, `ca_hour.png`, `ca_yearly_trend.png`
   - **CA Vehicles & Speeds:** `ca_body_type.png`, `ca_speed_limit.png` (includes a 40 mph reference line)
   - **Machine Learning:** `shap_summary.png`, `shap_beeswarm.png` (feature importance)

### Critical Context for Interpretation

**California's Ranking:** California has the highest raw *count* of pedestrian fatalities in the U.S. (6,496 from 2018-2023). However, by per-capita rate, it ranks #8. The top five states by rate are New Mexico (4.28), Florida (3.46), Arizona (3.45), South Carolina (3.45), and Louisiana (3.32).

**FARS Dataset Limitations:** The Fatality Analysis Reporting System (FARS) only contains crashes involving at least one fatality. This dataset cannot answer "what makes a crash fatal?" because there is no non-fatal control group. It answers: "Under what conditions do fatal crashes occur?" and "Within a fatal crash, who is most likely to die?"

---

## 2. Running the Data Pipeline

Follow these steps if you need to verify the results from scratch, add new data, or modify the analysis.

### Step 1: Install Python 3.13

- **Mac:** `brew install python@3.13` (requires Homebrew)
- **Windows/Linux:** Download directly from [python.org](https://www.python.org/downloads/)
- **Verify:** Run `python3.13 --version` in your terminal.

### Step 2: Setup Your Environment

Open your terminal and navigate to the project folder:

```bash
cd "path/to/Data analysis of car accident"
```

Create and activate an isolated virtual environment so you don't conflict with system packages:

```bash
# Create the environment
python3.13 -m venv .venv

# Activate (Mac/Linux)
source .venv/bin/activate

# Activate (Windows)
.venv\Scripts\activate
```

Your terminal prompt should now begin with `(.venv)`.

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**Mac Users Only:** XGBoost requires an additional system library:

```bash
brew install libomp
export DYLD_LIBRARY_PATH=/opt/homebrew/opt/libomp/lib
```

### Step 4: Download Raw FARS Data

The 2 GB FARS dataset is not included in this package.

1. Go to the [NHTSA FARS Download Page](https://www.nhtsa.gov/file-downloads?p=nhtsa/downloads/FARS).
2. Download the "National CSV" zip file for each year (2018-2023).
3. Extract them into a new folder named `fars_data/` in the project root. It must look exactly like this:

```
fars_data/
├── FARS2018NationalCSV/
│   ├── accident.csv
│   ├── person.csv
│   ├── vehicle.csv
│   └── pbtype.csv
├── FARS2019NationalCSV/
│   └── ...
└── ... (same for 2020, 2021, 2022, 2023)
```

### Step 5: Execute the Scripts

Run the scripts sequentially. Intermediate results cache automatically in `data/processed/`, allowing you to rerun individual scripts later without starting over.

```bash
python src/01_load.py        # Loads and combines all CSVs (~2 mins)
python src/02_filter.py      # Filters for relevant data (~10s)
python src/03_merge.py       # Joins accident, vehicle, and person tables (~10s)
python src/04_clean.py       # Standardizes formats and names (~5s)
python src/05_rankings.py    # Generates geographic rankings (~5s)
python src/06_model.py       # Trains XGBoost and generates SHAP charts (~1 min)
python src/07_california.py  # Isolates CA data and tests hypotheses (~5s)
```

---

## 3. Common Modifications

You can tweak the analysis by making minor edits to the code. No deep coding knowledge is required.

**Add 2024 Data:** Extract `FARS2024NationalCSV.zip` into `fars_data/`. Open `src/01_load.py`, locate `YEARS = list(range(2018, 2024))`, change `2024` to `2025`, and re-run the pipeline.

**Analyze a Different State:** Open `src/07_california.py`. Change `CA_STATE_CODE = 6` to your target state's FIPS code (e.g., `48` for TX, `12` for FL). Full list at the [Census FIPS reference](https://www.census.gov/library/reference/code-lists/ansi.html).

**Add ML Features:** Open `src/06_model.py`. Find the `FEATURES = [...]` list and add any column name present in the cleaned data. Re-run `06_model.py`.

**Adjust Model Tuning:** Open `src/06_model.py`. Locate the `xgb.XGBClassifier(...)` block to manually tweak parameters like `n_estimators`, `max_depth`, or `learning_rate`.

---

## 4. Troubleshooting Guide

| Error / Symptom | Likely Cause | Solution |
|---|---|---|
| `ModuleNotFoundError: No module named 'pandas'` | Virtual environment not active. | Run `source .venv/bin/activate` (or Windows equivalent). |
| `XGBoostError: libxgboost.dylib could not be loaded` | Missing libomp (Mac only). | Run the Homebrew install/export commands in Step 3. |
| `FileNotFoundError: .../accident.csv` | FARS data missing or misnamed. | Ensure `fars_data/` matches the folder structure in Step 4. |
| `ParserError: Expected X fields, saw Y` | Corrupted zip download. | Re-download the specific year's zip file from NHTSA. |
| A generated column is completely empty (NaN) | FARS schema changed for a specific year. | Open `src/03_merge.py` and remove the column from the `*_COLS` lists. |

---

## 5. Data Dictionary (California Dataset)

The master file (`california_pedestrian_crashes.csv`) contains 66 columns. Note: Native FARS columns are in ALL-CAPS; engineered features created by this pipeline are in lowercase.

### Identifiers & Geography

| Column | Meaning |
|---|---|
| `ST_CASE` | Unique FARS case ID (resets annually) |
| `FARS_YEAR` | Year of the crash (2018-2023) |
| `COUNTYNAME` / `CITYNAME` | Location of the crash |
| `LATITUDE` / `LONGITUD` | Exact GPS coordinates |

### Time & Environment

| Column | Meaning |
|---|---|
| `HOUR` / `MONTH` / `DAY_WEEKNAME` | Temporal data |
| `LGT_CONDNAME` | Lighting conditions (e.g., "Daylight", "Dark - Not Lighted") |
| `WEATHERNAME` | Weather category |
| `is_night` | [1/0] True if conditions were dark |

### Location & Roadway

| Column | Meaning |
|---|---|
| `TYP_INTNAME` | Intersection status (e.g., "Not an Intersection") |
| `VSPD_LIM` | Posted speed limit (mph) |
| `PBCWALKNAME` | Presence of a marked crosswalk ("Yes" or "None Noted") |
| `no_crosswalk` | [1/0] True if no marked crosswalk was present |
| `high_speed_road` | [1/0] True if posted limit >= 45 mph |

### Vehicle & Demographics

| Column | Meaning |
|---|---|
| `BODY_TYPNAME` | Striking vehicle body type |
| `TRAV_SP` | Striking vehicle's actual speed (mph) -- frequently unreported |
| `large_vehicle` | [1/0] True if struck by an SUV, pickup, van, or large truck |
| `AGE` / `SEX` | Pedestrian demographic details |
| `PEDCTYPENAME` | Pedestrian crash scenario (e.g., dart/dash, walking with traffic) |

### Outcomes

| Column | Meaning |
|---|---|
| `INJ_SEVNAME` | Severity of injury (e.g., "Fatal Injury (K)") |
| `is_fatal` | [1/0] True if this specific pedestrian died |

---

If you encounter pipeline-specific issues not covered here, refer to the docstrings at the top of each `src/*.py` file. They detail exactly what each script reads, processes, and writes.
