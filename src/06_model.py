"""
06_model.py — XGBoost + SHAP pattern discovery for pedestrian fatality risk.

Trains a gradient-boosted classifier on the cleaned pedestrian dataset to
predict whether a pedestrian involved in a crash will suffer a fatal injury.
Uses SHAP (Shapley Additive Explanations) to identify which features drive
that prediction — directly implementing the interpretable-ML approach
described in section 2.1 of the research proposal (Lou & Kim 2023,
Antariksa et al. 2025).

Features (all chosen to answer the user's pattern question — "night, fast
roads, no crosswalk, large vehicles"):
  - HOUR              (time of day)
  - is_night          (1 if LGT_COND indicates dark)
  - VSPD_LIM          (posted speed limit, mph)
  - high_speed_road   (1 if VSPD_LIM >= 45)
  - is_urban          (1 if urban, 0 if rural)
  - no_crosswalk      (1 if no crosswalk present at location)
  - large_vehicle     (1 if striking vehicle is SUV/pickup/van/large truck)
  - AGE               (pedestrian age)
  - SEX               (pedestrian sex, 1=male, 2=female)
  - TRAV_SP           (vehicle travel speed, mph)
  - WEATHER           (weather category code)

Target: is_fatal (1 if pedestrian's INJ_SEV == 4).

Outputs:
  - outputs/figures/shap_summary.png     : bar plot of mean |SHAP| per feature
  - outputs/figures/shap_beeswarm.png    : directional feature impact
  - outputs/figures/feature_importance.png : XGBoost gain importance
  - outputs/model_metrics.txt            : AUC, accuracy, confusion matrix
  - outputs/pattern_summary.csv          : univariate fatality rates by feature
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    classification_report,
    confusion_matrix,
)

import xgboost as xgb
import shap

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "HOUR",
    "is_night",
    "VSPD_LIM",
    "high_speed_road",
    "is_urban",
    "no_crosswalk",
    "large_vehicle",
    "AGE",
    "SEX",
    "TRAV_SP",
    "WEATHER",
]
TARGET = "is_fatal"


def main() -> None:
    df = pd.read_parquet(PROC / "cleaned_analysis.parquet")
    print(f"Loaded {len(df):,} pedestrian person-rows")

    # Ensure all features exist; drop any that don't.
    feats = [c for c in FEATURES if c in df.columns]
    missing = set(FEATURES) - set(feats)
    if missing:
        print(f"  [WARN] Missing features: {missing}")

    data = df[feats + [TARGET]].copy()
    # Coerce Int64 nullable to float so XGBoost handles NaN natively
    for c in feats:
        data[c] = pd.to_numeric(data[c], errors="coerce").astype(float)

    # Drop rows with missing target (shouldn't happen but be safe)
    data = data.dropna(subset=[TARGET])
    print(f"Modeling frame: {len(data):,} rows")
    print(f"Fatal rate: {data[TARGET].mean():.3f}")

    X = data[feats]
    y = data[TARGET].astype(int)

    # Stratified split — the dataset is heavily skewed toward fatal because
    # FARS only contains fatal crashes, so "non-fatal" = survived ped in a
    # fatal crash (a rare minority class here).
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Class imbalance: scale_pos_weight = (neg / pos)
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pos_weight = neg / max(pos, 1)
    print(f"Train class balance  neg={neg}  pos={pos}  spw={scale_pos_weight:.3f}")

    model = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="auc",
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # ---- Metrics -------------------------------------------------------
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["non-fatal", "fatal"])

    metrics_txt = (
        f"XGBoost pedestrian-fatality classifier\n"
        f"=======================================\n"
        f"Training rows : {len(X_train):,}\n"
        f"Test rows     : {len(X_test):,}\n"
        f"Features      : {feats}\n"
        f"\n"
        f"Test AUC      : {auc:.4f}\n"
        f"Test accuracy : {acc:.4f}\n"
        f"\n"
        f"Confusion matrix (rows=truth, cols=pred):\n{cm}\n\n"
        f"Classification report:\n{report}\n"
    )
    (OUT / "model_metrics.txt").write_text(metrics_txt)
    print("\n" + metrics_txt)

    # ---- XGBoost feature importance ------------------------------------
    importance = pd.DataFrame({
        "feature": feats,
        "gain_importance": model.feature_importances_,
    }).sort_values("gain_importance", ascending=False)
    print("\nXGBoost gain importance:")
    print(importance.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(importance["feature"][::-1], importance["gain_importance"][::-1], color="teal")
    ax.set_xlabel("Gain importance")
    ax.set_title("XGBoost feature importance — pedestrian fatality")
    plt.tight_layout()
    plt.savefig(FIG / "feature_importance.png", dpi=120)
    plt.close()

    # ---- SHAP explanations ---------------------------------------------
    print("\nComputing SHAP values (sample of 5,000)...")
    sample = X_test.sample(min(5_000, len(X_test)), random_state=0)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)

    # Bar plot (mean |SHAP|)
    plt.figure()
    shap.summary_plot(shap_values, sample, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(FIG / "shap_summary.png", dpi=120, bbox_inches="tight")
    plt.close()

    # Beeswarm (directional)
    plt.figure()
    shap.summary_plot(shap_values, sample, show=False)
    plt.tight_layout()
    plt.savefig(FIG / "shap_beeswarm.png", dpi=120, bbox_inches="tight")
    plt.close()

    # ---- Univariate "pattern table" for the thesis ---------------------
    # For each binary feature the user flagged, show fatality rate.
    patterns = []
    for col, label in [
        ("is_night", "Night (dark conditions)"),
        ("high_speed_road", "High-speed road (VSPD_LIM >= 45 mph)"),
        ("no_crosswalk", "No crosswalk at location"),
        ("large_vehicle", "Struck by SUV/pickup/van/large truck"),
        ("is_urban", "Urban setting"),
    ]:
        if col not in df.columns:
            continue
        sub = df[df[col].notna()]
        if len(sub) == 0:
            continue
        rate_true = sub.loc[sub[col] == 1, "is_fatal"].mean()
        rate_false = sub.loc[sub[col] == 0, "is_fatal"].mean()
        n_true = int((sub[col] == 1).sum())
        n_false = int((sub[col] == 0).sum())
        patterns.append({
            "pattern": label,
            "fatality_rate_when_TRUE": round(rate_true, 4),
            "fatality_rate_when_FALSE": round(rate_false, 4),
            "lift": round(rate_true / rate_false, 3) if rate_false else float("nan"),
            "n_TRUE": n_true,
            "n_FALSE": n_false,
        })
    patterns_df = pd.DataFrame(patterns)
    patterns_df.to_csv(OUT / "pattern_summary.csv", index=False)
    print("\n=== UNIVARIATE PATTERN SUMMARY ===")
    print(patterns_df.to_string(index=False))

    print("\nWrote:")
    print("  outputs/model_metrics.txt")
    print("  outputs/pattern_summary.csv")
    print("  outputs/figures/{feature_importance,shap_summary,shap_beeswarm}.png")


if __name__ == "__main__":
    main()
