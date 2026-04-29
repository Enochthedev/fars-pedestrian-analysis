"""
04_clean.py — Decode FARS sentinel values and engineer features for modeling.

FARS uses numeric sentinels for "Unknown"/"Not Reported":
  - AGE        : 998=Not Reported, 999=Unknown  -> NaN
  - SEX        : 8, 9                            -> NaN
  - HOUR       : 99 Unknown                      -> NaN
  - TRAV_SP    : 997=>151mph, 998=Not Reported, 999=Unknown -> NaN (keep 997 as 151)
  - VSPD_LIM   : 98, 99 unknown                  -> NaN
  - BODY_TYP   : 98, 99 unknown                  -> NaN
  - LGT_COND   : 8, 9 unknown                    -> NaN
  - WEATHER    : 98, 99 unknown                  -> NaN
  - PBCWALK    : 8, 9 unknown                    -> NaN

Engineered features for the ML model:
  - is_fatal        : target (INJ_SEV == 4)
  - is_night        : LGT_COND in {2=Dark Not Lighted, 3=Dark Lighted, 6=Dark Unknown}
  - is_urban        : RUR_URB == 2
  - high_speed_road : VSPD_LIM >= 45
  - no_crosswalk    : PBCWALK == 2 (None at all at the location)
  - large_vehicle   : BODY_TYP in SUV/pickup/van/truck groups
  - age_group       : <18 / 18-64 / 65+
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"


# FARS BODY_TYP groups (from NHTSA FARS Coding Manual)
# SUV: 14-19, 24, 25
# Pickup: 30-39
# Van: 20-22, 28-29
# Large truck: 60-79
LARGE_VEHICLE_BODY_TYPES = set(
    list(range(14, 20))    # SUVs
    + [24, 25]
    + list(range(30, 40))  # pickups
    + [20, 21, 22, 28, 29] # vans
    + list(range(60, 80))  # large/heavy trucks
)


def nullify(s: pd.Series, bad_values: set[int]) -> pd.Series:
    """Replace sentinel values with NaN."""
    return s.where(~s.isin(bad_values), np.nan)


def main() -> None:
    df = pd.read_parquet(PROC / "merged_analysis.parquet")
    print(f"Loaded merged analysis frame: {len(df):,} rows")

    # ---- Sentinels -----------------------------------------------------
    if "AGE" in df:
        df["AGE"] = nullify(df["AGE"], {998, 999})
    if "SEX" in df:
        df["SEX"] = nullify(df["SEX"], {8, 9})
    if "HOUR" in df:
        df["HOUR"] = nullify(df["HOUR"], {99})
    if "TRAV_SP" in df:
        # 997 = "151 mph or greater" — keep as 151 (meaningful)
        df["TRAV_SP"] = df["TRAV_SP"].where(df["TRAV_SP"] != 997, 151)
        df["TRAV_SP"] = nullify(df["TRAV_SP"], {998, 999})
    if "VSPD_LIM" in df:
        df["VSPD_LIM"] = nullify(df["VSPD_LIM"], {98, 99})
    if "BODY_TYP" in df:
        df["BODY_TYP"] = nullify(df["BODY_TYP"], {98, 99})
    if "LGT_COND" in df:
        df["LGT_COND"] = nullify(df["LGT_COND"], {8, 9})
    if "WEATHER" in df:
        df["WEATHER"] = nullify(df["WEATHER"], {98, 99})
    if "PBCWALK" in df:
        # FARS PBTYPE PBCWALK coding: 0="None Noted", 1="Yes", 9="Unknown"
        df["PBCWALK"] = nullify(df["PBCWALK"], {9})

    # ---- Engineered features -------------------------------------------
    df["is_fatal"] = (df["INJ_SEV"] == 4).astype(int)

    # LGT_COND: 2 = Dark - Not Lighted, 3 = Dark - Lighted,
    #           6 = Dark - Unknown Lighting
    df["is_night"] = df["LGT_COND"].isin([2, 3, 6]).astype("Int64")
    df.loc[df["LGT_COND"].isna(), "is_night"] = pd.NA

    df["is_urban"] = (df["RUR_URB"] == 2).astype("Int64")
    df.loc[df["RUR_URB"].isna(), "is_urban"] = pd.NA

    df["high_speed_road"] = (df["VSPD_LIM"] >= 45).astype("Int64")
    df.loc[df["VSPD_LIM"].isna(), "high_speed_road"] = pd.NA

    # PBCWALK: 0 = None Noted (no marked crosswalk), 1 = Yes (crosswalk present)
    # "no_crosswalk" is TRUE when no marked crosswalk was at the location.
    if "PBCWALK" in df:
        df["no_crosswalk"] = (df["PBCWALK"] == 0).astype("Int64")
        df.loc[df["PBCWALK"].isna(), "no_crosswalk"] = pd.NA

    df["large_vehicle"] = df["BODY_TYP"].isin(LARGE_VEHICLE_BODY_TYPES).astype("Int64")
    df.loc[df["BODY_TYP"].isna(), "large_vehicle"] = pd.NA

    # Age group
    def _age_group(a):
        if pd.isna(a):
            return pd.NA
        if a < 18:
            return "child"
        if a >= 65:
            return "senior"
        return "adult"

    df["age_group"] = df["AGE"].map(_age_group)

    # ---- Save ----------------------------------------------------------
    out = PROC / "cleaned_analysis.parquet"
    df.to_parquet(out, index=False)
    print(f"Wrote {out.name}: {len(df):,} rows, {len(df.columns)} cols")

    # Quick sanity report
    print("\nEngineered feature distributions (non-null):")
    for col in ["is_fatal", "is_night", "is_urban", "high_speed_road",
                "no_crosswalk", "large_vehicle"]:
        if col in df:
            vc = df[col].value_counts(dropna=False)
            print(f"  {col}:\n{vc.to_string()}\n")


if __name__ == "__main__":
    main()
