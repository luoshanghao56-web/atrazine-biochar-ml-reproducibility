"""Build the final XGBoost conformal, SHAP, and PDP manuscript figures.

Model selection is based only on the mean training-internal five-fold CV score
across the 10 repeated record-level splits. The final hyperparameter set is the
XGBoost configuration whose internal-CV score is closest to that 10-repeat
mean; no held-out test metric is used for this choice. The fixed configuration
is then refitted once on all 190 model-development records for SHAP and PDP.

The main SHAP beeswarm contains exactly one point per original record and
feature (190 points per feature); repeated-split SHAP values are not pooled.
"""

from __future__ import annotations

import argparse

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from sklearn.pipeline import Pipeline
from xgboost import DMatrix

import model_validation as core


OUT = ROOT / "outputs"
MAIN = OUT / "main_figures"
DATAOUT = OUT / "supporting_data"
for folder in (MAIN, DATAOUT):
    folder.mkdir(parents=True, exist_ok=True)

CONFORMAL_DIR = OUT / "supporting_data"
BG = "#F3F6FA"
BLUE = "#5BA6C9"
RED = "#C84B3E"
PRED_BLUE = "#1769AA"
INTERVAL_BLUE = "#9DD0EB"
MEASURED_RED = "#D9472B"
PURPLE = "#9344BA"
PDP_FILL = "#DCC6E8"
PINK_BAR = "#E3C4EB"

DISPLAY = {"C0": r"$C_0$", "PH": "pH", "t_res": r"$t_{res}$"}
XLABELS = {
    "SSA": r"SSA (m$^2$ g$^{-1}$)", "Temp": "Temp (°C)",
    "H/C": "H/C", "APD": "APD (nm)", "t_res": r"$t_{res}$ (h)",
    "PH": "pH", "Dose": "Dose (mg)", "t": "t (h)",
}

plt.rcParams.update({
    "font.family": "Arial", "font.size": 12,
    "axes.titlesize": 14, "axes.labelsize": 14,
    "axes.titleweight": "bold", "axes.labelweight": "bold",
    "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
    "legend.fontsize": 10, "axes.facecolor": BG,
    "figure.facecolor": "white", "axes.edgecolor": "#4F5965",
    "axes.linewidth": 0.9,
})


def save(fig, stem: str) -> None:
    fig.savefig(MAIN / f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(MAIN / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def panel(ax, label: str) -> None:
    ax.text(-0.13, 1.045, label, transform=ax.transAxes, fontsize=14,
            fontweight="bold", va="bottom", ha="left")


def wilson(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def select_final_xgboost_configuration() -> tuple[dict, pd.DataFrame]:
    raw = pd.read_csv(core.OUTDIR / "record_random_raw.csv", encoding="utf-8-sig")
    model_summary = raw.groupby("Model", sort=False).agg(
        Training_internal_CV_R2_mean=("Best_inner_CV_R2", "mean"),
        Training_internal_CV_R2_SD=("Best_inner_CV_R2", "std"),
    ).reset_index()
    model_summary.to_csv(DATAOUT / "Model_Selection_Training_Internal_CV.csv",
                         index=False, encoding="utf-8-sig")

    xgb = raw[raw["Model"] == "XGBoost"].copy()
    mean_score = float(xgb["Best_inner_CV_R2"].mean())
    xgb["Distance_to_XGBoost_mean_internal_CV_R2"] = (
        xgb["Best_inner_CV_R2"] - mean_score).abs()
    xgb = xgb.sort_values("Distance_to_XGBoost_mean_internal_CV_R2", kind="stable")
    xgb["Selected_final_configuration"] = False
    xgb.loc[xgb.index[0], "Selected_final_configuration"] = True
    xgb.to_csv(DATAOUT / "Final_XGBoost_Hyperparameter_Selection_Audit.csv",
               index=False, encoding="utf-8-sig")
    selected = xgb.iloc[0]
    params = json.loads(selected["Best_params"])
    pd.DataFrame([{
        "Final_model": "XGBoost",
        "Selection_basis": "Highest 10-repeat mean training-internal 5-fold CV R2 among model types",
        "Hyperparameter_choice": "XGBoost configuration closest to its 10-repeat mean internal-CV R2",
        "Source_repetition": int(selected["Repetition"]),
        "Source_seed": int(selected["Seed"]),
        "XGBoost_mean_internal_CV_R2": mean_score,
        "Selected_internal_CV_R2": float(selected["Best_inner_CV_R2"]),
        "Best_params": json.dumps(params, sort_keys=True),
    }]).to_csv(DATAOUT / "Final_XGBoost_Model_Definition.csv",
               index=False, encoding="utf-8-sig")
    return params, model_summary


def make_final_model(df: pd.DataFrame, params: dict) -> Pipeline:
    model, _ = core.model_and_space("XGBoost", core.BASE_SEED + 60000)
    pipe = Pipeline([("preprocess", core.preprocessor()), ("model", model)])
    pipe.set_params(**{f"model__{key}": value for key, value in params.items()})
    pipe.fit(df[core.FEATURES], df[core.TARGET])
    return pipe


def figure4_xgboost() -> None:
    summary = pd.read_csv(CONFORMAL_DIR / "Record_Level_Conformal_Repetitions.csv",
                          encoding="utf-8-sig")
    bounds = pd.read_csv(CONFORMAL_DIR / "Record_Level_Conformal_Interval_Bounds.csv",
                         encoding="utf-8-sig")
    aggregate = summary.groupby(["Method", "Alpha"], sort=False).agg(
        Coverage_mean=("Coverage", "mean"), Coverage_SD=("Coverage", "std"),
        Width_mean=("Mean_width_mg_g", "mean"), Width_SD=("Mean_width_mg_g", "std"),
    ).reset_index()
    aggregate.to_csv(DATAOUT / "Figure_4_XGBoost_Repeated_Test_Summary.csv",
                     index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.4))
    methods = ["Standard split conformal", "Uncertainty-scaled split conformal"]
    labels = ["Standard", "Uncertainty-scaled"]
    colors = {0.10: BLUE, 0.05: RED}
    xloc = np.arange(2)
    bar_width = 0.34
    rng = np.random.default_rng(core.BASE_SEED + 45000)
    for j, alpha in enumerate((0.10, 0.05)):
        sub = aggregate[np.isclose(aggregate["Alpha"], alpha)].set_index("Method").loc[methods]
        offset = (j - 0.5) * bar_width
        means = sub["Coverage_mean"].to_numpy(float)
        sds = sub["Coverage_SD"].to_numpy(float)
        bars = axes[0, 0].bar(
            xloc + offset, means, bar_width, yerr=sds, capsize=3,
            color=colors[alpha], edgecolor="white",
            label=f"{int((1-alpha)*100)}% interval", zorder=2)
        for xpos, method in zip(xloc + offset, methods):
            values = summary[(summary["Method"] == method) &
                             np.isclose(summary["Alpha"], alpha)]["Coverage"].to_numpy(float)
            axes[0, 0].scatter(
                np.full(len(values), xpos) + rng.uniform(-0.045, 0.045, len(values)),
                values, s=18, color="#26323D", alpha=0.55, linewidths=0, zorder=4)
        for bar, value in zip(bars, means):
            axes[0, 0].text(bar.get_x()+bar.get_width()/2, value+0.018,
                            f"{value:.3f}", ha="center", va="bottom",
                            fontsize=9.6, fontweight="bold")

        mean_widths = sub["Width_mean"].to_numpy(float)
        width_sds = sub["Width_SD"].to_numpy(float)
        bars = axes[0, 1].bar(
            xloc + offset, mean_widths, bar_width, yerr=width_sds, capsize=3,
            color=colors[alpha], edgecolor="white",
            label=f"{int((1-alpha)*100)}% interval", zorder=2)
        for xpos, method in zip(xloc + offset, methods):
            values = summary[(summary["Method"] == method) &
                             np.isclose(summary["Alpha"], alpha)]["Mean_width_mg_g"].to_numpy(float)
            axes[0, 1].scatter(
                np.full(len(values), xpos) + rng.uniform(-0.045, 0.045, len(values)),
                values, s=18, color="#26323D", alpha=0.55, linewidths=0, zorder=4)
        for bar, value in zip(bars, mean_widths):
            axes[0, 1].text(bar.get_x()+bar.get_width()/2, value+1.0,
                            f"{value:.2f}", ha="center", va="bottom",
                            fontsize=9.6, fontweight="bold")

    axes[0, 0].axhline(0.90, color=BLUE, ls="--", lw=1.0)
    axes[0, 0].axhline(0.95, color=RED, ls="--", lw=1.0)
    axes[0, 0].set_xticks(xloc, labels)
    axes[0, 0].set_ylim(0, 1.18)
    axes[0, 0].set_ylabel("Empirical test coverage")
    axes[0, 0].set_title("Coverage across 10 held-out test evaluations")
    axes[0, 0].legend(loc="lower right")
    axes[0, 1].set_xticks(xloc, labels)
    top = float((aggregate["Width_mean"] + aggregate["Width_SD"]).max())
    axes[0, 1].set_ylim(0, top * 1.28)
    axes[0, 1].set_ylabel(r"Mean interval width (mg g$^{-1}$)")
    axes[0, 1].set_title("Interval width across 10 held-out tests")
    axes[0, 1].legend(loc="upper left")

    scaled95 = summary[(summary["Method"] == "Uncertainty-scaled split conformal") &
                       np.isclose(summary["Alpha"], 0.05)].copy()
    scaled95["Distance_to_mean_test_R2"] = (
        scaled95["Test_R2"] - scaled95["Test_R2"].mean()).abs()
    representative = int(scaled95.sort_values("Distance_to_mean_test_R2", kind="stable").iloc[0]["Repetition"])
    scaled95["Selected_for_panels_c_d"] = scaled95["Repetition"].eq(representative)
    scaled95.to_csv(DATAOUT / "Figure_4_Representative_Split_Selection.csv",
                    index=False, encoding="utf-8-sig")
    row = scaled95[scaled95["Repetition"] == representative].iloc[0]
    rep = bounds[(bounds["Repetition"] == representative) &
                 (bounds["Method"] == "Uncertainty-scaled split conformal") &
                 np.isclose(bounds["Alpha"], 0.05)].copy()
    observed = rep["Observed_qe"].to_numpy(float)
    predicted = rep["Predicted_qe"].to_numpy(float)
    lower = rep["Lower"].to_numpy(float)
    upper = rep["Upper"].to_numpy(float)
    covered = rep["Covered"].astype(str).str.lower().eq("true").to_numpy()
    ci_low, ci_high = wilson(int(covered.sum()), len(covered))
    axis_upper = max(110.0, float(np.ceil(max(upper.max(), observed.max())/10)*10))
    yerr = np.maximum(np.vstack([predicted-lower, upper-predicted]), 0.0)
    axes[1, 0].errorbar(
        observed, predicted, yerr=yerr, fmt="o", color=PRED_BLUE,
        ecolor="#7FB3D5", elinewidth=1.0, capsize=2.7, markersize=5.6,
        markeredgecolor="white", markeredgewidth=0.4)
    axes[1, 0].plot([0, axis_upper], [0, axis_upper], "--", color="#C0392B", lw=1.2)
    axes[1, 0].set_xlim(0, axis_upper)
    axes[1, 0].set_ylim(0, axis_upper)
    axes[1, 0].set_xlabel(r"Measured $q_e$ (mg g$^{-1}$)")
    axes[1, 0].set_ylabel(r"Predicted $q_e$ (mg g$^{-1}$)")
    axes[1, 0].set_title("Representative test set with 95% intervals")
    axes[1, 0].text(
        0.035, 0.965,
        f"Coverage = {float(row['Coverage']):.3f}\n"
        f"95% binomial CI = {ci_low:.3f}–{ci_high:.3f}\n"
        f"Width = {float(row['Mean_width_mg_g']):.2f}",
        transform=axes[1, 0].transAxes, va="top", fontsize=9.5,
        fontweight="bold", bbox={"boxstyle":"round,pad=.25",
        "facecolor":"white", "edgecolor":"#CBD5E1", "alpha":0.96})

    order = np.argsort(observed)
    xx = np.arange(len(order))
    axes[1, 1].fill_between(xx, lower[order], upper[order], color=INTERVAL_BLUE,
                            alpha=0.30, linewidth=0, label="95% interval", zorder=1)
    axes[1, 1].plot(xx, predicted[order], color=PRED_BLUE, lw=2.5,
                    label="XGBoost prediction", zorder=3)
    axes[1, 1].scatter(xx, observed[order], color=MEASURED_RED, s=39,
                       edgecolors="white", linewidths=0.65, zorder=5,
                       label="Measured value")
    axes[1, 1].set_xlim(-0.6, len(order)-0.25)
    # A small margin below zero prevents low-qe points and the prediction line
    # from being hidden by the bottom axis without changing the data scale.
    axes[1, 1].set_ylim(-0.035 * axis_upper, axis_upper)
    axes[1, 1].set_xlabel(r"Test samples sorted by measured $q_e$")
    axes[1, 1].set_ylabel(r"$q_e$ (mg g$^{-1}$)")
    axes[1, 1].set_title("Sorted representative-test intervals")
    axes[1, 1].legend(loc="upper left")
    for letter, ax in zip("abcd", axes.ravel()):
        ax.grid(False)
        panel(ax, letter)
    fig.suptitle("XGBoost split conformal prediction: standard and uncertainty-scaled intervals",
                 fontsize=17, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.91, bottom=0.085,
                        wspace=0.28, hspace=0.36)
    save(fig, "Figure_4_XGBoost_Repeated_8to2_Conformal_No_Grid")


def figure5_full_dataset_shap(df: pd.DataFrame, model: Pipeline) -> None:
    X_raw = df[core.FEATURES].copy()
    transformed = model.named_steps["preprocess"].transform(X_raw)
    shap_values = model.named_steps["model"].get_booster().predict(
        DMatrix(transformed), pred_contribs=True)[:, :-1]
    if shap_values.shape != (len(df), len(core.FEATURES)):
        raise RuntimeError(f"Unexpected SHAP shape: {shap_values.shape}")
    importance = np.mean(np.abs(shap_values), axis=0)
    order_desc = np.argsort(importance)[::-1]

    pd.DataFrame({
        "ID": df["ID"].astype(int),
        **{f"SHAP_{feature}": shap_values[:, j]
           for j, feature in enumerate(core.FEATURES)},
    }).to_csv(DATAOUT / "Final_XGBoost_TreeSHAP_190x16.csv",
              index=False, encoding="utf-8-sig")
    pd.DataFrame({
        "Feature": [core.FEATURES[j] for j in order_desc],
        "Mean_abs_SHAP": importance[order_desc],
    }).to_csv(DATAOUT / "Final_XGBoost_SHAP_Importance.csv",
              index=False, encoding="utf-8-sig")

    fig = plt.figure(figsize=(13.4, 7.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.72, 1.0], wspace=0.25,
                          left=0.075, right=0.985, top=0.86, bottom=0.11)
    ax = fig.add_subplot(gs[0, 0])
    top = ax.twiny()
    top.set_zorder(0)
    ax.set_zorder(1)
    top.patch.set_facecolor(BG)
    ax.patch.set_alpha(0)
    rng = np.random.default_rng(core.BASE_SEED + 61000)
    display_order = order_desc[::-1]
    for row, feature_idx in enumerate(display_order):
        raw = X_raw.iloc[:, feature_idx].to_numpy(float)
        low, high = np.nanpercentile(raw, [5, 95])
        scaled = np.clip((raw-low)/(high-low+1e-12), 0, 1)
        jitter = rng.normal(0, 0.075, len(df))
        ax.scatter(shap_values[:, feature_idx], row+jitter, c=scaled,
                   cmap="plasma", vmin=0, vmax=1, s=23, alpha=0.82,
                   edgecolors="none", zorder=5)
    top.barh(np.arange(len(display_order)), importance[display_order],
             height=0.72, color=PINK_BAR, alpha=0.82, zorder=1)
    top.set_xlabel("Mean(|SHAP value|)")
    top.set_xlim(left=0)
    ax.axvline(0, color="#555555", lw=1.0)
    ax.set_yticks(np.arange(len(display_order)), [
        f"{DISPLAY.get(core.FEATURES[j], core.FEATURES[j])} ({importance[j]:.3f})"
        for j in display_order])
    ax.set_xlabel(r"SHAP value (impact on predicted $q_e$, mg g$^{-1}$)")
    ax.set_title("SHAP summary and feature importance")
    ax.grid(False)
    panel(ax, "a")
    colorbar = fig.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap="plasma"),
        ax=ax, pad=0.018, fraction=0.035)
    colorbar.set_ticks([0, 1], labels=["Low", "High"])
    colorbar.set_label("Feature value")

    groups = {
        "Pyrolysis conditions": ["Temp", "t_res"],
        "Pore structure": ["SSA", "TPV", "APD"],
        "Elemental composition and ratios": ["C", "H", "O", "N", "H/C", "O/C", "(O+N)/C"],
        "Adsorption conditions": ["C0", "Dose", "PH", "t"],
    }
    group_values = np.asarray([
        sum(importance[core.FEATURES.index(feature)] for feature in features)
        for features in groups.values()
    ])
    pd.DataFrame({
        "Feature_group": list(groups), "SHAP_sum": group_values,
        "Contribution_percent": 100*group_values/group_values.sum(),
    }).to_csv(DATAOUT / "Final_XGBoost_SHAP_Group_Contribution.csv",
              index=False, encoding="utf-8-sig")
    ax2 = fig.add_subplot(gs[0, 1])
    wedges, _, _ = ax2.pie(
        group_values, autopct="%1.1f%%", startangle=110,
        colors=["#4C78A8", "#F58518", "#54A24B", "#E45756"],
        wedgeprops={"edgecolor":"white"},
        textprops={"fontsize":10, "fontweight":"bold"})
    ax2.set_title("Feature group\ncontribution")
    ax2.legend(
        wedges,
        [f"{name}: {100*value/group_values.sum():.1f}%"
         for name, value in zip(groups, group_values)],
        loc="upper center", bbox_to_anchor=(0.5, -0.02),
        frameon=False, fontsize=8.8)
    panel(ax2, "b")
    fig.suptitle("XGBoost SHAP Explainability Analysis",
                 fontsize=17, fontweight="bold", y=0.985)
    save(fig, "Figure_5_Final_XGBoost_SHAP_Full_190_One_Point_Per_Sample")


def figure6_final_pdp(df: pd.DataFrame, model: Pipeline) -> None:
    features = ["SSA", "Temp", "H/C", "APD", "t_res", "PH", "Dose", "t"]
    background = df[core.FEATURES].copy()
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.0))
    rows = []
    for i, (ax, feature) in enumerate(zip(axes.ravel(), features)):
        values = df[feature].to_numpy(float)
        low, high = np.nanpercentile(values, [5, 95])
        grid = np.linspace(low, high, 30)
        curve = []
        for value in grid:
            changed = background.copy()
            changed[feature] = value
            curve.append(float(np.mean(model.predict(changed))))
        curve = np.asarray(curve)
        for xvalue, yvalue in zip(grid, curve):
            rows.append({"Feature":feature, "Grid_value":xvalue,
                         "Mean_predicted_qe":yvalue})
        spread = max(float(np.ptp(curve)), 1.0)
        ymin = float(curve.min()-0.08*spread)
        ymax = float(curve.max()+0.12*spread)
        ax.fill_between(grid, ymin, curve, color=PDP_FILL, alpha=0.68, linewidth=0)
        ax.plot(grid, curve, color=PURPLE, lw=2.0)
        rug = values[(values >= low) & (values <= high)]
        ax.vlines(rug, ymin, ymin+0.04*(ymax-ymin), color="#555555",
                  alpha=0.28, linewidth=0.55)
        ax.set_xlim(low, high)
        ax.set_ylim(ymin, ymax)
        ax.set_title(DISPLAY.get(feature, feature))
        ax.set_xlabel(XLABELS[feature])
        ax.grid(False)
        panel(ax, chr(97+i))
    pd.DataFrame(rows).to_csv(DATAOUT / "Final_XGBoost_8_PDP_Values.csv",
                              index=False, encoding="utf-8-sig")
    fig.supylabel(r"Mean predicted $q_e$ (mg g$^{-1}$)", x=0.012,
                  fontsize=14, fontweight="bold")
    fig.suptitle("Key Partial Dependence Plots", fontsize=17,
                 fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.88, bottom=0.12,
                        wspace=0.30, hspace=0.48)
    save(fig, "Figure_6_Final_XGBoost_Key_8_PDP_Units_No_Grid")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--strict-selection",
        action="store_true",
        help=(
            "Require the training-internal CV comparison to select XGBoost. "
            "Use this for the publication run; omit it only for a reduced-budget "
            "execution smoke test."
        ),
    )
    args = parser.parse_args()
    df = core.load_data()
    params, summary = select_final_xgboost_configuration()
    selected_model = summary.sort_values(
        "Training_internal_CV_R2_mean", ascending=False
    ).iloc[0]["Model"]
    if selected_model != "XGBoost":
        message = (
            "Training-internal CV selected " + str(selected_model) +
            ", not XGBoost. This is expected only in a reduced-budget smoke "
            "test and must not be used as the publication result."
        )
        if args.strict_selection:
            raise RuntimeError(message)
        print("WARNING: " + message, flush=True)
    final_model = make_final_model(df, params)
    figure4_xgboost()
    figure5_full_dataset_shap(df, final_model)
    figure6_final_pdp(df, final_model)
    print(f"Completed: {OUT}", flush=True)


if __name__ == "__main__":
    main()
