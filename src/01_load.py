"""
01_load.py — Load raw FARS CSVs for 2018–2023 into consolidated DataFrames.

Loads four tables per year and concatenates across years:
  - accident.csv  (crash-level)
  - person.csv    (person-level)
  - vehicle.csv   (vehicle-level)
  - pbtype.csv    (pedestrian/bicyclist specifics — crosswalk, ped action)

Writes raw concatenated parquet files to data/processed/raw_*.parquet so that
downstream steps can reload fast without re-parsing CSVs.

Notes on FARS quirks:
  - ST_CASE is only unique within a year. We add a YEAR column to every row
    so downstream merges use (ST_CASE, YEAR) as the composite key.
  - File naming is inconsistent across years (accident.csv vs ACCIDENT.CSV).
    We resolve case-insensitively.
  - FARS uses Latin-1 encoding in older years, UTF-8 in newer ones. We try
    utf-8 first, then fall back to latin-1.
  - Some columns are present in some years and not others. We do not enforce
    a schema here — cleaning happens in 04_clean.py.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "fars_data"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

YEARS = list(range(2018, 2024))  # 2018..2023 inclusive
TABLES = ["accident", "person", "vehicle", "pbtype"]


def find_file(year_dir: Path, stem: str) -> Path | None:
    """Find a CSV file in year_dir matching stem, case-insensitive."""
    target = stem.lower()
    for p in year_dir.iterdir():
        if p.suffix.lower() == ".csv" and p.stem.lower() == target:
            return p
    return None


def read_csv_robust(path: Path) -> pd.DataFrame:
    """Read CSV trying utf-8 then latin-1.

    FARS CSVs occasionally contain unquoted commas in free-text fields
    (e.g., TWAY_ID location strings). The default C parser fails on these
    with ParserError. We:
      1) try the fast C parser first;
      2) fall back to the Python parser with on_bad_lines='skip' which
         is slower but tolerant.
    """
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
        except pd.errors.ParserError:
            # Retry this encoding with the Python engine
            try:
                return pd.read_csv(
                    path,
                    encoding=enc,
                    engine="python",
                    on_bad_lines="skip",
                )
            except UnicodeDecodeError:
                continue
    raise RuntimeError(f"Could not decode {path}")


def load_table(table: str) -> pd.DataFrame:
    """Load one table across all years and concatenate."""
    frames = []
    for year in YEARS:
        year_dir = RAW_DIR / f"FARS{year}NationalCSV"
        path = find_file(year_dir, table)
        if path is None:
            print(f"  [WARN] {year}: {table}.csv not found")
            continue
        df = read_csv_robust(path)
        # Normalize column names: strip whitespace and upper-case.
        # (2018 CSVs are delimited as ", " — the Python engine doesn't
        # strip leading spaces by default, leaving columns like ' ST_CASE'.)
        df.columns = [c.strip().upper() for c in df.columns]
        # Also strip whitespace from string values for same reason.
        obj_cols = df.select_dtypes(include="object").columns
        for c in obj_cols:
            df[c] = df[c].astype(str).str.strip()
        # Accident table already has a YEAR column; others don't necessarily.
        # Force a canonical FARS_YEAR column so we never collide with a
        # MOD_YEAR or similar field.
        df["FARS_YEAR"] = year
        frames.append(df)
        print(f"  {year} {table}: {len(df):>7,} rows, {len(df.columns)} cols")
    if not frames:
        raise RuntimeError(f"No data loaded for {table}")
    # sort=False keeps column order stable; concat unions columns across years.
    return pd.concat(frames, ignore_index=True, sort=False)


def sanitize_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce mixed-type object columns to string so parquet can write them.

    Across FARS years, some columns exist in one year and not another.
    When concat fills missing with NaN, the resulting object column has
    mixed str + float types that pyarrow refuses. We convert any object
    column to string, leaving true NaNs as empty strings.
    """
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype(str).where(df[col].notna(), None)
    return df


def main() -> None:
    for table in TABLES:
        print(f"\nLoading {table}...")
        df = load_table(table)
        df = sanitize_for_parquet(df)
        out = OUT_DIR / f"raw_{table}.parquet"
        df.to_parquet(out, index=False)
        print(f"  -> {out.name}: {len(df):,} total rows")


if __name__ == "__main__":
    main()
