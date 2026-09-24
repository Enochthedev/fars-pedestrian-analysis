"""
03_merge.py — Build the three output tables and the merged analysis frame.

Produces four parquet outputs in data/processed/:
  1. accident_table.parquet  — crash-level: when, where, conditions
  2. person_table.parquet    — pedestrians: age, sex, action, injury severity
                               (enriched with crosswalk fields from pbtype)
  3. vehicle_table.parquet   — vehicles that hit pedestrians: type, speed, factors
  4. merged_analysis.parquet — one row per (crash, pedestrian, striking-vehicle)
                               for ML training and pattern mining

Merge key: (ST_CASE, FARS_YEAR) — ST_CASE is not unique across years.

The "striking vehicle" for a pedestrian is the vehicle whose VEH_NO matches
the person's VEH_NO in FARS (pedestrians are linked to the striking vehicle
by VEH_NO in the person table, with VEH_NO=0 meaning "not in/on any vehicle",
so we need to use STR_VEH — the struck-vehicle number — which in FARS for
pedestrians actually points to the striking vehicle).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"


# ---- Column sets for each output table ----------------------------------

ACCIDENT_COLS = [
    # Keys
    "ST_CASE", "FARS_YEAR",
    # Where
    "STATE", "STATENAME", "COUNTY", "COUNTYNAME", "CITY", "CITYNAME",
    "LATITUDE", "LONGITUD",
    # When
    "MONTH", "MONTHNAME", "DAY", "DAY_WEEK", "DAY_WEEKNAME",
    "HOUR", "MINUTE",
    # Conditions
    "LGT_COND", "LGT_CONDNAME",
    "WEATHER", "WEATHERNAME",
    "RUR_URB", "RUR_URBNAME",
    "FUNC_SYS", "FUNC_SYSNAME",
    "ROUTE", "ROUTENAME",
    "TYP_INT", "TYP_INTNAME",
    "REL_ROAD", "REL_ROADNAME",
    # Counts
    "PEDS", "PERSONS", "FATALS",
]

PERSON_COLS = [
    # Keys
    "ST_CASE", "FARS_YEAR", "VEH_NO", "PER_NO",
    # STR_VEH = striking-vehicle number for non-motorists. Essential for
    # linking a pedestrian to the vehicle that hit them, because a
    # pedestrian's own VEH_NO is always 0 (they're not in a vehicle).
    "STR_VEH",
    # Who
    "AGE", "SEX", "SEXNAME",
    "PER_TYP", "PER_TYPNAME",
    "INJ_SEV", "INJ_SEVNAME",
    # Pedestrian action (from pbtype, merged in below)
    # columns added: PBCWALK, PBCWALKNAME, PEDCTYPE, PEDCTYPENAME,
    #                PEDLOC, PEDLOCNAME, PEDPOS, PEDPOSNAME
]

VEHICLE_COLS = [
    # Keys
    "ST_CASE", "FARS_YEAR", "VEH_NO",
    # What
    "BODY_TYP", "BODY_TYPNAME",
    "MAKE", "MAKENAME", "MODEL",
    "MOD_YEAR",
    # Speed
    "TRAV_SP", "VSPD_LIM",
    # Driver factors
    "DR_DRINK",
    "HIT_RUN", "HIT_RUNNAME",
]


def pick_existing(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """Return only those cols that actually exist in df."""
    return [c for c in cols if c in df.columns]


def main() -> None:
    print("Loading filtered tables...")
    accident = pd.read_parquet(PROC / "filtered_accident.parquet")
    person = pd.read_parquet(PROC / "filtered_person.parquet")
    vehicle = pd.read_parquet(PROC / "filtered_vehicle.parquet")
    pbtype = pd.read_parquet(PROC / "filtered_pbtype.parquet")

    # ---- Build Accident table ------------------------------------------
    acc_cols = pick_existing(accident, ACCIDENT_COLS)
    accident_table = accident[acc_cols].drop_duplicates(
        subset=["ST_CASE", "FARS_YEAR"]
    ).reset_index(drop=True)
    print(f"\nAccident table: {len(accident_table):,} rows, "
          f"{len(accident_table.columns)} cols")

    # ---- Build Person table (ped) + pbtype enrichment ------------------
    pb_enrich_cols = [
        "ST_CASE", "FARS_YEAR", "VEH_NO", "PER_NO",
        "PBCWALK", "PBCWALKNAME",
        "PEDCTYPE", "PEDCTYPENAME",
        "PEDLOC", "PEDLOCNAME",
        "PEDPOS", "PEDPOSNAME",
    ]
    pb_enrich_cols = pick_existing(pbtype, pb_enrich_cols)
    pbtype_slim = pbtype[pb_enrich_cols].drop_duplicates(
        subset=["ST_CASE", "FARS_YEAR", "VEH_NO", "PER_NO"]
    )

    per_cols = pick_existing(person, PERSON_COLS)
    person_table = person[per_cols].merge(
        pbtype_slim,
        on=["ST_CASE", "FARS_YEAR", "VEH_NO", "PER_NO"],
        how="left",
    )
    print(f"Person table:   {len(person_table):,} rows, "
          f"{len(person_table.columns)} cols")

    # ---- Build Vehicle table -------------------------------------------
    veh_cols = pick_existing(vehicle, VEHICLE_COLS)
    vehicle_table = vehicle[veh_cols].drop_duplicates(
        subset=["ST_CASE", "FARS_YEAR", "VEH_NO"]
    ).reset_index(drop=True)
    print(f"Vehicle table:  {len(vehicle_table):,} rows, "
          f"{len(vehicle_table.columns)} cols")

    # ---- Merge for ML analysis -----------------------------------------
    # One row per pedestrian, joined to the crash conditions and the vehicle
    # that struck them. Pedestrian's VEH_NO in FARS = the striking vehicle's
    # VEH_NO (this is the FARS convention for non-motorists).
    merged = person_table.merge(
        accident_table,
        on=["ST_CASE", "FARS_YEAR"],
        how="left",
        suffixes=("", "_acc"),
    )
    # Join striking vehicle on person.STR_VEH == vehicle.VEH_NO.
    # We rename vehicle.VEH_NO to STR_VEH temporarily for a clean merge key.
    veh_for_merge = vehicle_table.rename(columns={"VEH_NO": "STR_VEH"})
    merged = merged.merge(
        veh_for_merge,
        on=["ST_CASE", "FARS_YEAR", "STR_VEH"],
        how="left",
        suffixes=("", "_veh"),
    )
    print(f"\nMerged analysis frame: {len(merged):,} rows, "
          f"{len(merged.columns)} cols")

    # ---- Write outputs -------------------------------------------------
    accident_table.to_parquet(PROC / "accident_table.parquet", index=False)
    person_table.to_parquet(PROC / "person_table.parquet", index=False)
    vehicle_table.to_parquet(PROC / "vehicle_table.parquet", index=False)
    merged.to_parquet(PROC / "merged_analysis.parquet", index=False)

    # Also write CSV copies of the three headline tables for easy viewing
    out_csv = ROOT / "outputs"
    out_csv.mkdir(exist_ok=True)
    accident_table.to_csv(out_csv / "accident_table.csv", index=False)
    person_table.to_csv(out_csv / "person_table.csv", index=False)
    vehicle_table.to_csv(out_csv / "vehicle_table.csv", index=False)
    print("\nWrote outputs:")
    print("  data/processed/{accident,person,vehicle}_table.parquet")
    print("  data/processed/merged_analysis.parquet")
    print("  outputs/{accident,person,vehicle}_table.csv")


if __name__ == "__main__":
    main()
