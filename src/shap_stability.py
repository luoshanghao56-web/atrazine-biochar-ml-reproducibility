"""Feature-level TreeSHAP stability for the fixed, training-selected XGBoost model.

This sensitivity analysis fits the fixed final XGBoost configuration in each of
the ten record-level 8:2 training subsets.  It reports variability in mean
absolute SHAP importance and feature rank.  It does not pool SHAP points into
the manuscript's main beeswarm, which remains one refitted model on all 190
model-development records.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import DMatrix

import model_validation as core

OUT = ROOT / "outputs" / "shap_stability"
OUT.mkdir(parents=True, exist_ok=True)
FIGURE_OUT = ROOT / "outputs" / "supplementary_figures"
FIGURE_OUT.mkdir(parents=True, exist_ok=True)
PARAM_PATH = ROOT / "outputs" / "supporting_data" / "Final_XGBoost_Model_Definition.csv"

DISPLAY = {"C0": r"$C_0$", "PH": "pH", "t_res": r"$t_{res}$"}


def fitted_pipe(params: dict, seed: int, X: pd.DataFrame, y: pd.Series) -> Pipeline:
    model, _ = core.model_and_space("XGBoost", seed)
    pipe = Pipeline([("preprocess", core.preprocessor()), ("model", model)])
    pipe.set_params(**{f"model__{key}": value for key, value in params.items()})
    pipe.fit(X, y)
    return pipe


def shap_values(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    transformed = pipe.named_steps["preprocess"].transform(X)
    return pipe.named_steps["model"].get_booster().predict(
        DMatrix(transformed), pred_contribs=True
    )[:, :-1]


def main() -> None:
    df = core.load_data()
    pframe = pd.read_csv(PARAM_PATH, encoding="utf-8-sig")
    params = json.loads(pframe.loc[0, "Best_params"])
    X, y = df[core.FEATURES], df[core.TARGET]

    raw = []
    all_ranks = []
    for repetition in range(1, 11):
        seed = core.BASE_SEED + 10000 + repetition
        train_idx, _ = train_test_split(
            np.arange(len(df)), test_size=0.20, shuffle=True, random_state=seed
        )
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        pipe = fitted_pipe(params, seed, X_train, y_train)
        imp = np.abs(shap_values(pipe, X_train)).mean(axis=0)
        ranks = pd.Series(imp, index=core.FEATURES).rank(method="average", ascending=False)
        all_ranks.append(ranks.reindex(core.FEATURES).to_numpy(float))
        for feature, value in zip(core.FEATURES, imp):
            raw.append({
                "Repetition": repetition,
                "Training_n": len(train_idx),
                "Feature": feature,
                "Mean_abs_SHAP_mg_g": float(value),
                "Rank": float(ranks[feature]),
            })

    final_pipe = fitted_pipe(params, core.BASE_SEED + 60000, X, y)
    final_imp = np.abs(shap_values(final_pipe, X)).mean(axis=0)
    final_ranks = pd.Series(final_imp, index=core.FEATURES).rank(method="average", ascending=False)
    frame = pd.DataFrame(raw)
    summary = frame.groupby("Feature", sort=False).agg(
        Mean_abs_SHAP_mean_mg_g=("Mean_abs_SHAP_mg_g", "mean"),
        Mean_abs_SHAP_SD_mg_g=("Mean_abs_SHAP_mg_g", "std"),
        Rank_mean=("Rank", "mean"),
        Rank_SD=("Rank", "std"),
        Top5_frequency=("Rank", lambda s: float((s <= 5).mean())),
    ).reset_index()
    summary["Final_model_rank"] = summary["Feature"].map(final_ranks.to_dict())
    summary["Final_model_mean_abs_SHAP_mg_g"] = summary["Feature"].map(
        dict(zip(core.FEATURES, final_imp))
    )
    summary = summary.sort_values("Rank_mean", kind="stable")

    rank_matrix = np.asarray(all_ranks)
    corr_rows = []
    for repetition, values in enumerate(rank_matrix, 1):
        rho, p_value = spearmanr(values, final_ranks.reindex(core.FEATURES).to_numpy(float))
        corr_rows.append({"Repetition": repetition, "Spearman_rank_correlation_with_final": rho, "P_value": p_value})
    corr = pd.DataFrame(corr_rows)
    overall = pd.DataFrame([{
        "Analysis": "Ten record-level 8:2 training subsets; fixed training-selected XGBoost configuration",
        "Mean_Spearman_rank_correlation_with_final": corr["Spearman_rank_correlation_with_final"].mean(),
        "SD_Spearman_rank_correlation_with_final": corr["Spearman_rank_correlation_with_final"].std(ddof=1),
        "Top5_features_with_frequency_ge_0_80": "; ".join(summary.loc[summary.Top5_frequency >= .80, "Feature"]),
    }])

    frame.to_csv(OUT / "Table_S6_SHAP_Stability_Raw_10_Repetitions.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUT / "Table_S6_SHAP_Stability_Summary.csv", index=False, encoding="utf-8-sig")
    corr.to_csv(OUT / "Table_S6_SHAP_Rank_Correlation_by_Repetition.csv", index=False, encoding="utf-8-sig")
    overall.to_csv(OUT / "Table_S6_SHAP_Stability_Overall.csv", index=False, encoding="utf-8-sig")

    plt.rcParams.update({
        "font.family": "Arial", "font.size": 11, "axes.titlesize": 13,
        "axes.labelsize": 12, "axes.titleweight": "bold", "axes.labelweight": "bold",
        "figure.facecolor": "white", "axes.facecolor": "#F3F6FA",
        "axes.edgecolor": "#4F5965", "axes.linewidth": .9,
    })
    plot = summary.sort_values("Rank_mean", ascending=False)
    labels = [DISPLAY.get(f, f) for f in plot["Feature"]]
    ypos = np.arange(len(plot))
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 7.4), gridspec_kw={"wspace": .33})
    axes[0].barh(ypos, plot["Mean_abs_SHAP_mean_mg_g"],
                 xerr=plot["Mean_abs_SHAP_SD_mg_g"], color="#78ADD0", alpha=.86,
                 edgecolor="white", capsize=3)
    axes[0].set_yticks(ypos, labels)
    axes[0].set_xlabel(r"Mean absolute SHAP value across 10 training subsets (mg g$^{-1}$)")
    axes[0].set_title("a  Feature-importance magnitude")
    axes[0].grid(False)

    rng = np.random.default_rng(core.BASE_SEED + 990)
    for y0, feature in zip(ypos, plot["Feature"]):
        vals = frame.loc[frame.Feature.eq(feature), "Rank"].to_numpy(float)
        axes[1].scatter(vals, np.full(len(vals), y0) + rng.normal(0, .055, len(vals)),
                        s=22, color="#9344BA", alpha=.65, edgecolors="none")
    axes[1].errorbar(plot["Rank_mean"], ypos, xerr=plot["Rank_SD"], fmt="o",
                     color="#3C296A", ecolor="#3C296A", capsize=3, markersize=4.5,
                     label="Mean rank ± SD")
    axes[1].set_yticks(ypos, labels)
    axes[1].set_xlabel("SHAP importance rank (1 = highest)")
    axes[1].set_xlim(16.6, .4)
    axes[1].set_title("b  Rank stability across 10 training subsets")
    axes[1].legend(loc="lower right", frameon=False, fontsize=9)
    axes[1].grid(False)
    fig.suptitle("XGBoost TreeSHAP Stability under Repeated Record-Level Splits", fontsize=16, fontweight="bold", y=.98)
    fig.text(.5, .015,
             f"Mean Spearman rank correlation with the final 190-record model = {overall.iloc[0,1]:.3f} ± {overall.iloc[0,2]:.3f}",
             ha="center", fontsize=10.5)
    fig.savefig(FIGURE_OUT / "Figure_S4.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(FIGURE_OUT / "Figure_S4.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(summary.to_string(index=False))
    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()
