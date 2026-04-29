"""
08_property_damage_analysis.py — Pedestrian fatality vs. vehicle damage analysis.

Hypothesis under test
---------------------
Low-speed vehicle-pedestrian collisions often produce only property damage
to the vehicle (no occupant injury) yet are lethal for pedestrians. We
therefore filter for crashes where:
    - vehicle DEFORMED in {0=No Damage, 2=Minor Damage}
    - no driver or passenger was injured (INJ_SEV == 0 for PER_TYP in {1,2})
    - the pedestrian was fatally injured (INJ_SEV == 4)

This script enriches the existing pedestrian merged frame with:
    - DEFORMED / DEFORMEDNAME    (extent of vehicle damage)
    - occupants_uninjured        (1 if no driver/passenger was injured)
    - driver_distracted          (1 if any non-zero distraction code,
                                   from FARS distract.csv per-driver file)

Outputs
-------
  outputs/property_damage_analysis.csv          one row per pedestrian, full cohort
  outputs/property_damage_hypothesis.csv        filtered to the hypothesis
  outputs/property_damage_report.txt            counts + factor breakdown
  outputs/figures/pd_*.png                      visualisations
  outputs/property_damage_model_metrics.txt     XGBoost AUC + SHAP for the
                                                "fatal pedestrian despite minor
                                                vehicle damage" classifier

Note on framing
---------------
"Predict pedestrian fatality" using FARS-only data still has the survivor-
bias caveat from earlier scripts (FARS only contains fatal crashes). What
we can legitimately predict here is: GIVEN a fatal crash with a struck
pedestrian, what factors distinguish crashes where the vehicle had only
minor/no damage from those with disabling damage? That's the surrogate
question for "low-speed lethality."
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report

import xgboost as xgb
import shap

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "fars_data"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

YEARS = list(range(2018, 2024))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def find_file(year_dir: Path, stem: str) -> Path | None:
    target = stem.lower()
    for p in year_dir.iterdir():
        if p.suffix.lower() == ".csv" and p.stem.lower() == target:
            return p
    return None


def read_csv_robust(path: Path) -> pd.DataFrame:
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
        except pd.errors.ParserError:
            try:
                return pd.read_csv(path, encoding=enc, engine="python",
                                   on_bad_lines="skip")
            except UnicodeDecodeError:
                continue
    raise RuntimeError(f"Could not decode {path}")


def load_distract() -> pd.DataFrame:
    """Concatenate all years of distract.csv into a single frame."""
    frames = []
    for year in YEARS:
        path = find_file(RAW / f"FARS{year}NationalCSV", "distract")
        if path is None:
            print(f"  [WARN] distract.csv missing for {year}")
            continue
        df = read_csv_robust(path)
        df.columns = [c.strip().upper() for c in df.columns]
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].astype(str).str.strip()
        df["FARS_YEAR"] = year
        frames.append(df)
    return pd.concat(frames, ignore_index=True, sort=False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading cleaned pedestrian analysis frame...")
    ped = pd.read_parquet(PROC / "cleaned_analysis.parquet")
    print(f"  {len(ped):,} pedestrian person-rows")

    # --- Add DEFORMED from raw_vehicle ------------------------------------
    print("\nAttaching vehicle DEFORMED damage code...")
    veh = pd.read_parquet(PROC / "raw_vehicle.parquet")
    veh = veh.dropna(subset=["ST_CASE", "FARS_YEAR", "VEH_NO"])
    veh["ST_CASE"] = veh["ST_CASE"].astype("int64")
    veh["FARS_YEAR"] = veh["FARS_YEAR"].astype("int64")
    veh["VEH_NO"] = veh["VEH_NO"].astype("int64")

    deform_cols = ["ST_CASE", "FARS_YEAR", "VEH_NO",
                   "DEFORMED", "DEFORMEDNAME"]
    deform_cols = [c for c in deform_cols if c in veh.columns]
    veh_slim = veh[deform_cols].rename(columns={"VEH_NO": "STR_VEH"})

    ped = ped.merge(
        veh_slim, on=["ST_CASE", "FARS_YEAR", "STR_VEH"], how="left",
    )
    print(f"  DEFORMED reported for {ped['DEFORMED'].notna().sum():,} of "
          f"{len(ped):,} pedestrian rows")

    # --- Compute occupants_uninjured per crash -----------------------------
    # An "occupant" = PER_TYP 1 (driver) or 2 (passenger).
    # uninjured = INJ_SEV == 0 (No Apparent Injury).
    print("\nComputing occupants_uninjured per crash...")
    raw_per = pd.read_parquet(PROC / "raw_person.parquet")
    raw_per = raw_per.dropna(subset=["ST_CASE", "FARS_YEAR"])
    raw_per["ST_CASE"] = raw_per["ST_CASE"].astype("int64")
    raw_per["FARS_YEAR"] = raw_per["FARS_YEAR"].astype("int64")
    occ = raw_per[raw_per["PER_TYP"].isin([1, 2])]
    # any_occupant_injured = TRUE if any occupant has INJ_SEV != 0 (and != 9)
    occ_grp = (
        occ.assign(injured=((occ["INJ_SEV"] != 0) & (occ["INJ_SEV"] != 9)).astype(int))
        .groupby(["ST_CASE", "FARS_YEAR"])["injured"]
        .max()
        .reset_index()
        .rename(columns={"injured": "any_occupant_injured"})
    )
    occ_grp["occupants_uninjured"] = 1 - occ_grp["any_occupant_injured"]

    ped = ped.merge(occ_grp[["ST_CASE", "FARS_YEAR", "occupants_uninjured"]],
                    on=["ST_CASE", "FARS_YEAR"], how="left")
    print(f"  occupants_uninjured set on {ped['occupants_uninjured'].notna().sum():,} rows")

    # --- Add driver_distracted from distract.csv ---------------------------
    print("\nLoading distract.csv across all years...")
    dst = load_distract()
    # MDRDSTRD = manner of distraction (FARS code). 0 = Not Distracted,
    # higher numbers = various distraction types. 96/97/98/99 are Unknown
    # variants we treat as missing.
    print(f"  distract rows total: {len(dst):,}")

    UNKNOWN = {96, 97, 98, 99}
    dst["distracted"] = (
        dst["MDRDSTRD"].notna()
        & (~dst["MDRDSTRD"].isin(UNKNOWN))
        & (dst["MDRDSTRD"] != 0)
    ).astype(int)
    # distract.csv has one row per (ST_CASE, VEH_NO, MDRDSTRD code) — collapse:
    dst_grp = (
        dst.groupby(["ST_CASE", "FARS_YEAR", "VEH_NO"])["distracted"]
        .max()
        .reset_index()
        .rename(columns={"VEH_NO": "STR_VEH", "distracted": "driver_distracted"})
    )
    ped = ped.merge(dst_grp, on=["ST_CASE", "FARS_YEAR", "STR_VEH"], how="left")
    # If unmerged, treat as not distracted (most common case in FARS)
    ped["driver_distracted"] = ped["driver_distracted"].fillna(0).astype(int)
    print(f"  driver_distracted: TRUE on {int(ped['driver_distracted'].sum()):,} rows")

    # --- Engineered feature: low_vehicle_damage ----------------------------
    # 0 = No Damage, 2 = Minor Damage  -> the "property damage only" group.
    # 4 = Functional, 6 = Disabling    -> NOT property-damage-only.
    ped["low_vehicle_damage"] = ped["DEFORMED"].isin([0, 2]).astype("Int64")
    ped.loc[ped["DEFORMED"].isna(), "low_vehicle_damage"] = pd.NA

    # --- Save full enriched cohort -----------------------------------------
    full_csv = OUT / "property_damage_analysis.csv"
    ped.to_csv(full_csv, index=False)
    print(f"\nWrote full enriched cohort: {full_csv.name} ({len(ped):,} rows)")

    # --- Hypothesis subset -------------------------------------------------
    hyp = ped[
        (ped["is_fatal"] == 1)
        & (ped["low_vehicle_damage"] == 1)
        & (ped["occupants_uninjured"] == 1)
    ].copy()
    print(f"\n=== HYPOTHESIS SUBSET ===")
    print(f"  Pedestrian fatal + low vehicle damage + occupants uninjured:"
          f" {len(hyp):,} crashes")

    hyp_csv = OUT / "property_damage_hypothesis.csv"
    hyp.to_csv(hyp_csv, index=False)

    # --- Factor breakdown for the hypothesis subset ------------------------
    def pct_table(df: pd.DataFrame, col: str, label: str, top: int = 8) -> str:
        if col not in df.columns:
            return f"{label}: column not in frame\n"
        vc = df[col].value_counts(dropna=False).head(top)
        total = len(df)
        lines = [f"{label}:"]
        for k, v in vc.items():
            lines.append(f"  {str(k)[:50]:<52} {v:>5,}  ({100*v/total:.1f}%)")
        return "\n".join(lines) + "\n"

    report_lines = [
        "Property-Damage-Only Vehicle Crashes With Pedestrian Fatality",
        "FARS 2018-2023, all states",
        "=" * 70,
        f"Total pedestrian rows in dataset       : {len(ped):,}",
        f"  Fatal pedestrians                    : {int((ped['is_fatal']==1).sum()):,}",
        f"  Of those, with DEFORMED reported     : {int(((ped['is_fatal']==1) & ped['DEFORMED'].notna()).sum()):,}",
        f"  Of those, vehicle had Minor/No damage: {int(((ped['is_fatal']==1) & (ped['low_vehicle_damage']==1)).sum()):,}",
        f"  Hypothesis subset (also: occupants uninjured): {len(hyp):,}",
        "",
        "Among hypothesis subset (n = {0:,}):".format(len(hyp)),
        "-" * 70,
        pct_table(hyp, "LGT_CONDNAME", "Light condition"),
        pct_table(hyp, "TYP_INTNAME", "Intersection type"),
        pct_table(hyp, "WEATHERNAME", "Weather"),
        pct_table(hyp, "BODY_TYPNAME", "Striking vehicle body type", top=10),
        pct_table(hyp, "SEXNAME", "Pedestrian sex"),
        pct_table(hyp, "age_group", "Age group"),
    ]

    # Speed at impact summary
    if "TRAV_SP" in hyp.columns:
        ts = hyp["TRAV_SP"].dropna()
        if len(ts):
            report_lines.append(
                f"Travel speed (TRAV_SP, mph): n={len(ts):,}  "
                f"median={ts.median():.0f}  mean={ts.mean():.1f}  "
                f"<=25mph={int((ts<=25).sum()):,}  "
                f"<=35mph={int((ts<=35).sum()):,}  "
                f">40mph={int((ts>40).sum()):,}\n"
            )
    if "VSPD_LIM" in hyp.columns:
        vs = hyp["VSPD_LIM"].dropna()
        if len(vs):
            report_lines.append(
                f"Posted speed limit (VSPD_LIM, mph): n={len(vs):,}  "
                f"median={vs.median():.0f}  mean={vs.mean():.1f}  "
                f"<=25mph={int((vs<=25).sum()):,}  "
                f"<=35mph={int((vs<=35).sum()):,}  "
                f">40mph={int((vs>40).sum()):,}\n"
            )

    # Driver distraction
    if "driver_distracted" in hyp.columns:
        dn = hyp["driver_distracted"].sum()
        report_lines.append(
            f"Driver distraction (any non-zero code): "
            f"{int(dn):,} of {len(hyp):,}  ({100*dn/len(hyp):.1f}%)\n"
        )

    report = "\n".join(report_lines)
    (OUT / "property_damage_report.txt").write_text(report)
    print("\n" + report)

    # --- Visualisations ---------------------------------------------------
    if len(hyp) > 0:
        # Light condition
        lgt = hyp["LGT_CONDNAME"].value_counts().head(6)
        if len(lgt):
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.barh(lgt.index[::-1], lgt.values[::-1], color="midnightblue")
            ax.set_xlabel("Hypothesis-subset crashes")
            ax.set_title("Lighting (low-damage vehicle, ped fatal)")
            plt.tight_layout()
            plt.savefig(FIG / "pd_lighting.png", dpi=120)
            plt.close()

        # Body type
        bt = hyp["BODY_TYPNAME"].value_counts().head(8)
        bt.index = [str(x)[:42] for x in bt.index]
        if len(bt):
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.barh(bt.index[::-1], bt.values[::-1], color="indianred")
            ax.set_xlabel("Hypothesis-subset crashes")
            ax.set_title("Striking vehicle body type (low-damage, ped fatal)")
            plt.tight_layout()
            plt.savefig(FIG / "pd_body_type.png", dpi=120)
            plt.close()

        # Intersection type
        ti = hyp["TYP_INTNAME"].value_counts().head(6)
        if len(ti):
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.barh(ti.index[::-1], ti.values[::-1], color="darkgreen")
            ax.set_xlabel("Hypothesis-subset crashes")
            ax.set_title("Intersection type (low-damage, ped fatal)")
            plt.tight_layout()
            plt.savefig(FIG / "pd_intersection.png", dpi=120)
            plt.close()

        # Speed limit histogram
        if "VSPD_LIM" in hyp.columns:
            sp = hyp["VSPD_LIM"].dropna()
            sp = sp[(sp >= 5) & (sp <= 80)]
            if len(sp):
                fig, ax = plt.subplots(figsize=(8, 4.5))
                ax.hist(sp, bins=range(5, 85, 5),
                        color="slategray", edgecolor="black")
                ax.axvline(40, color="red", linestyle="--", label="40 mph")
                ax.set_xlabel("Posted speed limit (mph)")
                ax.set_ylabel("Hypothesis-subset crashes")
                ax.set_title("Speed limit (low-damage vehicle, ped fatal)")
                ax.legend()
                plt.tight_layout()
                plt.savefig(FIG / "pd_speed_limit.png", dpi=120)
                plt.close()

    # --- Predictive model -------------------------------------------------
    # Question: GIVEN a fatal pedestrian crash, can we predict whether the
    # striking vehicle ended up with only minor/no damage (the "low-speed
    # lethality" cohort)?
    print("\nTraining XGBoost: low_vehicle_damage as target on fatal peds...")
    fatal = ped[ped["is_fatal"] == 1].copy()
    feats = [
        "HOUR", "is_night", "VSPD_LIM", "high_speed_road",
        "is_urban", "no_crosswalk", "large_vehicle",
        "AGE", "SEX", "TRAV_SP", "WEATHER",
        "driver_distracted", "TYP_INT",
    ]
    feats = [c for c in feats if c in fatal.columns]
    data = fatal[feats + ["low_vehicle_damage"]].dropna(subset=["low_vehicle_damage"]).copy()
    for c in feats:
        data[c] = pd.to_numeric(data[c], errors="coerce").astype(float)
    print(f"  modeling rows: {len(data):,}")
    if len(data) > 1000:
        X = data[feats]
        y = data["low_vehicle_damage"].astype(int)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        spw = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
        model = xgb.XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, eval_metric="auc",
            scale_pos_weight=spw, tree_method="hist",
            random_state=42, n_jobs=-1,
        )
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_te)[:, 1]
        pred = model.predict(X_te)
        auc = roc_auc_score(y_te, proba)
        report_str = classification_report(y_te, pred,
                                           target_names=["high_damage", "low_damage"])
        metrics = (
            "Property-damage prediction model\n"
            f"Test AUC: {auc:.4f}\n"
            f"Train n={len(X_tr):,}  Test n={len(X_te):,}\n"
            f"Positive class = low_vehicle_damage (no/minor damage)\n\n"
            f"Features: {feats}\n\n"
            f"{report_str}\n"
        )
        (OUT / "property_damage_model_metrics.txt").write_text(metrics)
        print("\n" + metrics)

        # Feature importance
        imp = pd.DataFrame({"feature": feats,
                            "gain_importance": model.feature_importances_}
                           ).sort_values("gain_importance", ascending=False)
        print("Feature importance:")
        print(imp.to_string(index=False))

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(imp["feature"][::-1], imp["gain_importance"][::-1],
                color="purple")
        ax.set_xlabel("XGBoost gain importance")
        ax.set_title("What predicts low vehicle damage given a fatal ped crash?")
        plt.tight_layout()
        plt.savefig(FIG / "pd_feature_importance.png", dpi=120)
        plt.close()

        # SHAP
        sample = X_te.sample(min(3000, len(X_te)), random_state=0)
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(sample)
        plt.figure()
        shap.summary_plot(sv, sample, plot_type="bar", show=False)
        plt.tight_layout()
        plt.savefig(FIG / "pd_shap_summary.png", dpi=120, bbox_inches="tight")
        plt.close()
        plt.figure()
        shap.summary_plot(sv, sample, show=False)
        plt.tight_layout()
        plt.savefig(FIG / "pd_shap_beeswarm.png", dpi=120, bbox_inches="tight")
        plt.close()
    else:
        print("  Not enough rows with non-null target; skipping model.")


if __name__ == "__main__":
    main()
