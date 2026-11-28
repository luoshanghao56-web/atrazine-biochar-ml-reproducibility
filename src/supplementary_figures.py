"""Generate supplementary figures from the frozen data and saved model outputs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

import model_validation as core


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIGURES = OUT / "supplementary_figures"
DATA = OUT / "supporting_data"
FIGURES.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

BG = "#F3F6FA"
PURPLE = "#9344BA"
MODEL_COLORS = {"RF": "#4BAFC6", "XGBoost": "#E67E22", "GBR": "#55A868", "LightGBM": "#C44E52"}
DISPLAY = {"C0": r"$C_0$", "PH": "pH", "t_res": r"$t_{res}$"}
XLABELS = {
    "Temp": "Temp (°C)", "t_res": r"$t_{res}$ (h)",
    "SSA": r"SSA (m$^2$ g$^{-1}$)", "TPV": r"TPV (cm$^3$ g$^{-1}$)",
    "APD": "APD (nm)", "C": "C (%)", "H": "H (%)", "O": "O (%)", "N": "N (%)",
    "H/C": "H/C", "O/C": "O/C", "(O+N)/C": "(O+N)/C",
    "C0": r"$C_0$ (mg L$^{-1}$)", "Dose": "Dose (mg)", "PH": "pH", "t": "t (h)",
}

plt.rcParams.update({
    "font.family": "Arial", "font.size": 10.5, "axes.titlesize": 12,
    "axes.labelsize": 11, "axes.titleweight": "bold", "axes.labelweight": "bold",
    "axes.facecolor": BG, "figure.facecolor": "white", "axes.edgecolor": "#4F5965",
})


def save(fig, stem):
    fig.savefig(FIGURES / f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def final_model(frame: pd.DataFrame) -> Pipeline:
    definition = pd.read_csv(DATA / "Final_XGBoost_Model_Definition.csv", encoding="utf-8-sig")
    params = json.loads(definition.loc[0, "Best_params"])
    model, _ = core.model_and_space("XGBoost", core.BASE_SEED + 60000)
    pipe = Pipeline([("preprocess", core.preprocessor()), ("model", model)])
    pipe.set_params(**{f"model__{key}": value for key, value in params.items()})
    pipe.fit(frame[core.FEATURES], frame[core.TARGET])
    return pipe


def scatter_matrix(frame: pd.DataFrame) -> None:
    features = ["SSA", "Temp", "C", "t"]
    fig, axes = plt.subplots(4, 4, figsize=(10.5, 10.5), constrained_layout=True)
    rng = np.random.default_rng(core.BASE_SEED)
    for row, y_name in enumerate(features):
        for column, x_name in enumerate(features):
            ax = axes[row, column]
            if row == column:
                ax.hist(frame[x_name], bins=18, color="#4C91C6", alpha=.86, edgecolor="white")
            else:
                ax.scatter(frame[x_name], frame[y_name], s=13, facecolors="none",
                           edgecolors="#2E86C1", linewidths=.65, alpha=.62)
            ax.grid(False)
            if row == len(features) - 1:
                ax.set_xlabel(DISPLAY.get(x_name, x_name))
            else:
                ax.set_xticklabels([])
            if column == 0:
                ax.set_ylabel(DISPLAY.get(y_name, y_name))
            else:
                ax.set_yticklabels([])
    fig.suptitle("Scatter Matrix of Selected Input Features", fontsize=16, fontweight="bold")
    save(fig, "Figure_S1")


def complete_pdp(frame: pd.DataFrame, pipe: Pipeline) -> None:
    fig, axes = plt.subplots(4, 4, figsize=(13.2, 11.2), constrained_layout=True)
    values_output = []
    background = frame[core.FEATURES].copy()
    for index, (ax, feature) in enumerate(zip(axes.flat, core.FEATURES)):
        raw = frame[feature].to_numpy(float)
        low, high = np.nanpercentile(raw, [5, 95])
        grid = np.linspace(low, high, 45)
        pdp = []
        for value in grid:
            changed = background.copy()
            changed[feature] = value
            pdp.append(float(np.mean(pipe.predict(changed))))
        pdp = np.asarray(pdp)
        values_output.extend({
            "Feature": feature, "Grid_value": float(x), "Mean_predicted_qe": float(y),
            "Grid_lower_percentile": 5, "Grid_upper_percentile": 95,
        } for x, y in zip(grid, pdp))
        baseline = float(pdp.min())
        ax.plot(grid, pdp, color=PURPLE, lw=1.8)
        ax.fill_between(grid, baseline, pdp, color="#DCC6E8", alpha=.55)
        rug_y = ax.get_ylim()[0]
        ax.plot(np.clip(raw, low, high), np.full_like(raw, rug_y), "|",
                color="#555", alpha=.24, markersize=4)
        ax.set_xlim(low, high)
        ax.set_title(DISPLAY.get(feature, feature), fontsize=10.5)
        ax.set_xlabel(XLABELS[feature], fontsize=8.5)
        if index % 4 == 0:
            ax.set_ylabel(r"Mean predicted $q_e$ (mg g$^{-1}$)", fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        ax.grid(False)
    pd.DataFrame(values_output).to_csv(
        DATA / "Figure_S5_Final_XGBoost_Complete_16_PDP_Values.csv",
        index=False, encoding="utf-8-sig",
    )
    fig.suptitle("Complete Partial Dependence Plots of the Final XGBoost Model",
                 fontsize=16, fontweight="bold")
    save(fig, "Figure_S5")


def validation_robustness() -> None:
    specifications = [
        ("Record-level\n10×8:2", core.OUTDIR / "record_random_summary.csv", "Model", "R2_SD"),
        ("System-level\n10×8:2", core.OUTDIR / "system_grouped_summary.csv", "Model", "R2_SD"),
        ("Source-level\n10×5-fold", OUT / "source_grouped_validation" / "aggregate.csv", "Method", "R2_sd"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), constrained_layout=True)
    for ax, (title, path, key, sd_column) in zip(axes, specifications):
        table = pd.read_csv(path, encoding="utf-8-sig").set_index(key).loc[core.MODELS].reset_index()
        ax.bar(table[key], table["R2_mean"], yerr=table[sd_column],
               color=[MODEL_COLORS[name] for name in table[key]],
               alpha=.75, capsize=4, edgecolor="white")
        ax.axhline(0, color="black", lw=1)
        ax.set_title(title)
        ax.set_ylabel(r"$R^2$ (mean ± SD)")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(False)
    fig.suptitle("Performance under Record-, System-, and Source-Level Validation",
                 fontsize=16, fontweight="bold")
    save(fig, "Figure_S3")


def repeated_test_distributions() -> None:
    raw = pd.read_csv(core.OUTDIR / "record_random_raw.csv", encoding="utf-8-sig")
    metrics = [("R2", r"$R^2$"), ("RMSE_mg_g", r"RMSE (mg g$^{-1}$)"),
               ("MAE_mg_g", r"MAE (mg g$^{-1}$)")]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.5), constrained_layout=True)
    rng = np.random.default_rng(core.BASE_SEED + 41000)
    for ax, (column, ylabel) in zip(axes, metrics):
        arrays = [raw.loc[raw.Model.eq(name), column].to_numpy(float) for name in core.MODELS]
        boxes = ax.boxplot(arrays, patch_artist=True, widths=.58, showfliers=False,
                           medianprops={"color": "black", "linewidth": 1.4})
        for patch, name in zip(boxes["boxes"], core.MODELS):
            patch.set_facecolor(MODEL_COLORS[name]); patch.set_alpha(.55)
        for position, (name, values) in enumerate(zip(core.MODELS, arrays), 1):
            ax.scatter(position + rng.uniform(-.10, .10, len(values)), values,
                       s=25, color=MODEL_COLORS[name], alpha=.72,
                       edgecolors="white", linewidths=.3)
        ax.set_xticks(range(1, 5), core.MODELS, rotation=18)
        ax.set_ylabel(ylabel)
        ax.grid(False)
    fig.suptitle("Held-Out Test Performance across 10 Repeated Record-Level Splits",
                 fontsize=16, fontweight="bold")
    save(fig, "Figure_S2")


def main() -> None:
    frame = core.load_data()
    pipe = final_model(frame)
    scatter_matrix(frame)
    complete_pdp(frame, pipe)
    validation_robustness()
    repeated_test_distributions()
    print(FIGURES)


if __name__ == "__main__":
    main()

