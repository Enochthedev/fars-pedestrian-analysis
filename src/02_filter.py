"""
02_filter.py — Filter FARS data to the pedestrian cohort.

Pedestrian identification in FARS:
  - person.PER_TYP == 5  means "Pedestrian"
  - person.PER_TYP == 6  means "Bicyclist" (we EXCLUDE)
  - person.INJ_SEV == 4  means "Fatal Injury (K)"
  - person.INJ_SEV in {0,1,2,3,5} are various non-fatal categories
  - INJ_SEV 6 = died prior to crash; 9 = unknown (we drop unknowns)

We keep BOTH fatal and non-fatal pedestrian rows because the user's proposal
wants the ML model to learn fatal-vs-non-fatal patterns, and because FARS
only includes crashes with at least one fatality — so "non-fatal pedestrian"
here means a pedestrian who was *in* a fatal crash but themselves survived
(important nuance, documented for the thesis).

After identifying ped crashes, we keep only the accident/vehicle rows for
those ST_CASEs so the downstream merge has a clean join space.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"


def normalize_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure ST_CASE, FARS_YEAR, VEH_NO, PER_NO are consistent int dtype.

    Across years the Python CSV engine (used when handling malformed lines)
    sometimes introduces NaNs that promote these id columns to float, which
    then silently breaks merges against int columns in other files. We drop
    the few rows with missing keys and cast back to int64.
    """
    for col in ("ST_CASE", "FARS_YEAR", "VEH_NO", "PER_NO"):
        if col in df.columns:
            before = len(df)
            df = df.dropna(subset=[col])
            dropped = before - len(df)
            if dropped:
                print(f"    dropped {dropped} rows with null {col}")
            df[col] = df[col].astype("int64")
    return df


def main() -> None:
    print("Loading raw tables...")
    accident = pd.read_parquet(PROC / "raw_accident.parquet")
    person = pd.read_parquet(PROC / "raw_person.parquet")
    vehicle = pd.read_parquet(PROC / "raw_vehicle.parquet")
    pbtype = pd.read_parquet(PROC / "raw_pbtype.parquet")
    print(f"  accident={len(accident):,}  person={len(person):,}  "
          f"vehicle={len(vehicle):,}  pbtype={len(pbtype):,}")

    print("\nNormalizing key dtypes...")
    print("  accident:")
    accident = normalize_keys(accident)
    print("  person:")
    person = normalize_keys(person)
    print("  vehicle:")
    vehicle = normalize_keys(vehicle)
    print("  pbtype:")
    pbtype = normalize_keys(pbtype)

    # --- Filter persons: pedestrians only (PER_TYP == 5) ---
    ped = person[person["PER_TYP"] == 5].copy()
    print(f"\nPedestrian person-rows: {len(ped):,}")

    # Distribution of injury severity (sanity check)
    print("Injury severity distribution (pedestrians):")
    if "INJ_SEVNAME" in ped.columns:
        print(ped["INJ_SEVNAME"].value_counts(dropna=False).to_string())
    else:
        print(ped["INJ_SEV"].value_counts(dropna=False).to_string())

    # --- Identify pedestrian case IDs ---
    # Composite key (ST_CASE, FARS_YEAR) because ST_CASE recycles across years.
    ped_keys = ped[["ST_CASE", "FARS_YEAR"]].drop_duplicates()
    print(f"\nUnique pedestrian crashes (ST_CASE, YEAR): {len(ped_keys):,}")

    # --- Filter accident & vehicle to those crashes ---
    accident_ped = accident.merge(ped_keys, on=["ST_CASE", "FARS_YEAR"], how="inner")
    vehicle_ped = vehicle.merge(ped_keys, on=["ST_CASE", "FARS_YEAR"], how="inner")
    print(f"Pedestrian-crash accident rows: {len(accident_ped):,}")
    print(f"Pedestrian-crash vehicle rows:  {len(vehicle_ped):,}")

    # pbtype is already only pedestrian/bicyclist; filter to peds (PBPTYPE 5)
    # In FARS, PBPTYPE: 5=Pedestrian, 6=Bicyclist, 7=Other cyclist, 9=Unknown
    pbtype_ped = pbtype[pbtype.get("PBPTYPE", 5) == 5].copy()
    print(f"Pedestrian pbtype rows:         {len(pbtype_ped):,}")

    # --- Write filtered tables ---
    accident_ped.to_parquet(PROC / "filtered_accident.parquet", index=False)
    ped.to_parquet(PROC / "filtered_person.parquet", index=False)
    vehicle_ped.to_parquet(PROC / "filtered_vehicle.parquet", index=False)
    pbtype_ped.to_parquet(PROC / "filtered_pbtype.parquet", index=False)
    print("\nWrote filtered_*.parquet to data/processed/")


if __name__ == "__main__":
    main()
