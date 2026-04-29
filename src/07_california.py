"""
07_california.py — California pedestrian crash extraction + pattern verification.

Purpose
-------
1) Filter the cleaned national FARS dataset down to California (STATE == 6)
   pedestrian person-rows for 2018-2023.
2) Produce ONE consolidated CSV containing every crash characteristic
   needed for ML training, simulation input, and visualization.
3) Verify the five "ML Model Expectations" the user documented:
     1. Lighting (LGT_COND) : ~77% of fatalities occur in the dark
     2. Road design (TYP_INT): ~74% of deaths at non-intersections
     3. Vehicle mass (BODY_TYP): SUVs/Light Trucks over-represented
     4. Speed (TRAV_SP / VSPD_LIM): fatalities spike on roads > 40 mph
     5. Demographics (SEX): ~70% male

Outputs
-------
  outputs/california_pedestrian_crashes.csv  (consolidated, one row per ped)
  outputs/california_verification_report.txt (5-hypothesis verification)
  outputs/figures/ca_*.png                   (visualizations)

Notes
-----
- FARS only records fatal crashes, so "fatal vs non-fatal" in CA = the same
  within-fatal-crash severity story flagged in the earlier analysis. For
  California, we proceed with BOTH: full cohort for ML and fatal-only for
  the pattern verification (that's how the screenshot percentages are
  framed — "of fatalities").
- California STATE code in FARS is 6 (FIPS 06).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

CA_STATE_CODE = 6

# Columns the consolidated CSV should contain. Anything missing in the
# cleaned parquet will be skipped automatically.
CONSOLIDATED_COLS = [
    # Identifiers
    "ST_CASE", "FARS_YEAR", "VEH_NO", "STR_VEH", "PER_NO",
    # Location
    "STATE", "STATENAME",
    "COUNTY", "COUNTYNAME",
    "CITY", "CITYNAME",
    "LATITUDE", "LONGITUD",
    # Time
    "MONTH", "DAY", "DAY_WEEK", "DAY_WEEKNAME",
    "HOUR", "MINUTE",
    # Conditions
    "LGT_COND", "LGT_CONDNAME",
    "WEATHER", "WEATHERNAME",
    "RUR_URB", "RUR_URBNAME",
    "FUNC_SYS", "FUNC_SYSNAME",
    "ROUTE", "ROUTENAME",
    "TYP_INT", "TYP_INTNAME",
    "REL_ROAD", "REL_ROADNAME",
    # Person / pedestrian
    "AGE", "SEX", "SEXNAME",
    "PER_TYP", "PER_TYPNAME",
    "INJ_SEV", "INJ_SEVNAME",
    "PBCWALK", "PBCWALKNAME",
    "PEDCTYPE", "PEDCTYPENAME",
    "PEDLOC", "PEDLOCNAME",
    "PEDPOS", "PEDPOSNAME",
    # Striking vehicle
    "BODY_TYP", "BODY_TYPNAME",
    "MAKE", "MAKENAME", "MODEL", "MOD_YEAR",
    "TRAV_SP", "VSPD_LIM",
    "DR_DRINK", "HIT_RUN", "HIT_RUNNAME",
    # Engineered features (for ML input)
    "is_fatal", "is_night", "is_urban",
    "high_speed_road", "no_crosswalk", "large_vehicle", "age_group",
]


def verify_hypotheses(fatal: pd.DataFrame) -> dict:
    """Compute the five pattern verification percentages for fatal peds."""
    out = {}

    # 1) Lighting — share in dark (LGT_COND 2,3,6)
    lit = fatal["LGT_COND"].notna().sum()
    dark_mask = fatal["LGT_COND"].isin([2, 3, 6])
    out["lighting_dark_pct"] = round(100 * dark_mask.sum() / lit, 1) if lit else None
    out["lighting_n_valid"] = int(lit)

    # 2) Non-intersection (TYP_INT == 1)
    int_valid = fatal["TYP_INT"].notna().sum()
    non_int = (fatal["TYP_INT"] == 1).sum()
    out["non_intersection_pct"] = round(100 * non_int / int_valid, 1) if int_valid else None
    out["non_intersection_n_valid"] = int(int_valid)

    # 3) SUV/Light truck share (large_vehicle==1)
    lv_valid = fatal["large_vehicle"].notna().sum()
    lv = (fatal["large_vehicle"] == 1).sum()
    out["large_vehicle_pct"] = round(100 * lv / lv_valid, 1) if lv_valid else None
    out["large_vehicle_n_valid"] = int(lv_valid)

    # Also compute the relative share vs sedans to get at the "81% increase"
    # claim. The screenshot wording ("81% increase in lethality") requires a
    # non-fatal baseline we do NOT have in FARS — so we report *proportional
    # representation* in fatal crashes instead of a lethality ratio, and
    # explain the caveat in the report.

    # 4) Speed — two angles:
    #    (a) posted speed >= 40 mph
    #    (b) travel speed > 40 mph when reported
    spd_valid = fatal["VSPD_LIM"].notna().sum()
    over40 = (fatal["VSPD_LIM"] > 40).sum()
    out["speed_limit_over_40_pct"] = round(100 * over40 / spd_valid, 1) if spd_valid else None
    out["speed_limit_n_valid"] = int(spd_valid)

    trav_valid = fatal["TRAV_SP"].notna().sum()
    trav_over40 = (fatal["TRAV_SP"] > 40).sum()
    out["trav_sp_over_40_pct"] = round(100 * trav_over40 / trav_valid, 1) if trav_valid else None
    out["trav_sp_n_valid"] = int(trav_valid)

    # 5) Sex == 1 (male)
    sex_valid = fatal["SEX"].notna().sum()
    male = (fatal["SEX"] == 1).sum()
    out["male_pct"] = round(100 * male / sex_valid, 1) if sex_valid else None
    out["male_n_valid"] = int(sex_valid)

    return out


def write_report(stats: dict, total_fatal: int, total_rows: int) -> str:
    """Format the verification report as a plain-text summary."""
    expected = {
        "1. Lighting (dark)": ("77%", stats.get("lighting_dark_pct")),
        "2. Non-intersection": ("74%", stats.get("non_intersection_pct")),
        "3. SUV / Light truck share": ("n/a (see note)", stats.get("large_vehicle_pct")),
        "4. Speed limit > 40 mph": ("spike", stats.get("speed_limit_over_40_pct")),
        "4b. Travel speed > 40 mph": ("spike", stats.get("trav_sp_over_40_pct")),
        "5. Male": ("70%", stats.get("male_pct")),
    }

    lines = [
        "California Pedestrian Fatality Pattern Verification (FARS 2018-2023)",
        "=" * 70,
        f"Total CA pedestrian person-rows: {total_rows:,}",
        f"Fatal CA pedestrian person-rows: {total_fatal:,}",
        "",
        "Hypothesis vs observed (of fatal CA pedestrians):",
        "-" * 70,
    ]
    for label, (exp, obs) in expected.items():
        obs_str = f"{obs}%" if obs is not None else "no data"
        lines.append(f"  {label:<32} expected {exp:<10}  observed {obs_str}")
    lines.append("")
    lines.append("Sample sizes (fatal CA peds with the field reported):")
    lines.append(f"  lighting          n={stats.get('lighting_n_valid'):,}")
    lines.append(f"  intersection      n={stats.get('non_intersection_n_valid'):,}")
    lines.append(f"  vehicle body type n={stats.get('large_vehicle_n_valid'):,}")
    lines.append(f"  posted speed      n={stats.get('speed_limit_n_valid'):,}")
    lines.append(f"  travel speed      n={stats.get('trav_sp_n_valid'):,}")
    lines.append(f"  sex               n={stats.get('male_n_valid'):,}")
    lines.append("")
    lines.append("Notes:")
    lines.append("  - 'Dark' = LGT_COND in {Dark-NotLighted, Dark-Lighted, Dark-Unknown}.")
    lines.append("  - 'Non-intersection' = TYP_INT == 1 (Not an Intersection).")
    lines.append("  - 'SUV/Light truck' = BODY_TYP in the SUV+Pickup+Van+LargeTruck groups.")
    lines.append("    FARS has no non-fatal baseline, so we report the SHARE of fatal")
    lines.append("    pedestrians struck by large vehicles, NOT an '81% increase in")
    lines.append("    lethality' (that would require CRSS non-fatal data).")
    lines.append("  - Travel speed (TRAV_SP) is only reported in ~30-40% of FARS records;")
    lines.append("    posted speed limit (VSPD_LIM) has much better coverage.")
    return "\n".join(lines)


def main() -> None:
    print("Loading cleaned national analysis frame...")
    df = pd.read_parquet(PROC / "cleaned_analysis.parquet")
    print(f"  {len(df):,} rows")

    # ---- Filter to California -------------------------------------------
    ca = df[df["STATE"] == CA_STATE_CODE].copy()
    print(f"\nCalifornia pedestrian person-rows: {len(ca):,}")
    print(f"  fatal: {int((ca['is_fatal']==1).sum()):,}")
    print(f"  non-fatal: {int((ca['is_fatal']==0).sum()):,}")

    # ---- Consolidated CSV (ML / sim input) ------------------------------
    cols = [c for c in CONSOLIDATED_COLS if c in ca.columns]
    consolidated = ca[cols].copy()
    out_csv = OUT / "california_pedestrian_crashes.csv"
    consolidated.to_csv(out_csv, index=False)
    print(f"\nWrote {out_csv.name}: {len(consolidated):,} rows, {len(cols)} cols")

    # ---- Pattern verification on CA fatal cohort ------------------------
    fatal = ca[ca["is_fatal"] == 1]
    stats = verify_hypotheses(fatal)
    report = write_report(stats, total_fatal=len(fatal), total_rows=len(ca))
    (OUT / "california_verification_report.txt").write_text(report)
    print("\n" + report)

    # ---- Visualizations -------------------------------------------------
    # (a) Light condition bar chart
    lgt = fatal["LGT_CONDNAME"].value_counts().head(6)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(lgt.index[::-1], lgt.values[::-1], color="midnightblue")
    ax.set_xlabel("CA fatal pedestrian crashes 2018-2023")
    ax.set_title("California pedestrian fatalities by light condition")
    plt.tight_layout()
    plt.savefig(FIG / "ca_lighting.png", dpi=120)
    plt.close()

    # (b) Intersection type bar chart
    ti = fatal["TYP_INTNAME"].value_counts().head(6)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(ti.index[::-1], ti.values[::-1], color="darkgreen")
    ax.set_xlabel("CA fatal pedestrian crashes 2018-2023")
    ax.set_title("California pedestrian fatalities by intersection type")
    plt.tight_layout()
    plt.savefig(FIG / "ca_intersection.png", dpi=120)
    plt.close()

    # (c) Striking-vehicle body type (top 10)
    bt = fatal["BODY_TYPNAME"].value_counts().head(10)
    # Truncate long FARS labels
    bt.index = [str(x)[:45] + ("..." if len(str(x)) > 45 else "") for x in bt.index]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(bt.index[::-1], bt.values[::-1], color="indianred")
    ax.set_xlabel("CA fatal pedestrian crashes 2018-2023")
    ax.set_title("California: striking vehicle body type")
    plt.tight_layout()
    plt.savefig(FIG / "ca_body_type.png", dpi=120)
    plt.close()

    # (d) Posted speed limit histogram
    sp = fatal["VSPD_LIM"].dropna()
    sp = sp[(sp >= 5) & (sp <= 80)]  # drop obvious junk
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(sp, bins=range(5, 85, 5), color="slategray", edgecolor="black")
    ax.axvline(40, color="red", linestyle="--", label="40 mph")
    ax.set_xlabel("Posted speed limit (mph)")
    ax.set_ylabel("CA fatal ped crashes")
    ax.set_title("California pedestrian fatalities by posted speed limit")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG / "ca_speed_limit.png", dpi=120)
    plt.close()

    # (e) Hour-of-day timeline
    hr = fatal["HOUR"].dropna().astype(int)
    hr = hr[hr < 24].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(hr.index, hr.values, color="darkorange")
    ax.set_xticks(range(0, 24))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("CA fatal ped crashes")
    ax.set_title("California pedestrian fatalities by hour of day (2018-2023)")
    plt.tight_layout()
    plt.savefig(FIG / "ca_hour.png", dpi=120)
    plt.close()

    # (f) Year trend
    yr = fatal.groupby("FARS_YEAR").size()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(yr.index, yr.values, marker="o", linewidth=2, color="crimson")
    ax.set_xlabel("Year")
    ax.set_ylabel("Fatal pedestrian crashes")
    ax.set_title("California pedestrian fatalities 2018-2023")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "ca_yearly_trend.png", dpi=120)
    plt.close()

    print("\nFigures written to outputs/figures/ca_*.png:")
    for f in sorted(FIG.glob("ca_*.png")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
