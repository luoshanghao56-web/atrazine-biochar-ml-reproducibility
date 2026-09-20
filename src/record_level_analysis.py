"""Create Figures 1-6 from the latest 190-record data and repeated 8:2 results.

Figure 1 uses the full harmonized dataset. Figures 2-6 use only ten repeated
record-level random 8:2 evaluations. Grouped-validation results are intentionally
excluded from these main figures and remain available for supplementary use.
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
import seaborn as sns
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.stats import gaussian_kde
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import DMatrix

import model_validation as core


OUT = ROOT / "outputs"
MAIN = OUT / "main_figures"
SUPP = OUT / "supplementary_figures"
DATAOUT = OUT / "supporting_data"
for folder in (MAIN, SUPP, DATAOUT):
    folder.mkdir(parents=True, exist_ok=True)

BG = "#F3F6FA"
TEAL = "#42B7C5"
ORANGE = "#F3AA63"
PURPLE = "#9344BA"
BAR = "#E3C4EB"
BLUE = "#5AA6C9"
RED = "#CF4B3E"
MODEL_COLORS = {"RF": "#1f77b4", "XGBoost": "#ff7f0e", "GBR": "#2ca02c", "LightGBM": "#d62728"}
DISPLAY = {"C0": r"$C_0$", "PH": "pH", "t_res": "t_res"}
PDP_XLABEL = {
    "Temp": r"Temp (°C)",
    "t_res": r"$t_{res}$ (h)",
    "SSA": r"SSA (m$^2$ g$^{-1}$)",
    "TPV": r"TPV (cm$^3$ g$^{-1}$)",
    "APD": "APD (nm)",
    "C": "C (%)", "H": "H (%)", "O": "O (%)", "N": "N (%)",
    "H/C": "H/C", "O/C": "O/C", "(O+N)/C": "(O+N)/C",
    "C0": r"$C_0$ (mg L$^{-1}$)",
    "Dose": "Dose (mg)",
    "PH": "pH",
    "t": "t (h)",
}

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "axes.facecolor": BG,
    "figure.facecolor": "white",
    "axes.edgecolor": "#4F5965",
    "axes.linewidth": 0.9,
})


def save(fig, stem: str) -> None:
    fig.savefig(MAIN / f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(MAIN / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_supp(fig, stem: str) -> None:
    fig.savefig(SUPP / f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(SUPP / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def panel(ax, label: str, parens: bool = False) -> None:
    ax.text(-0.16, 1.04, f"({label})" if parens else label,
            transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom")


def pipeline_from_clean_params(model_name: str, seed: int, clean: dict) -> Pipeline:
    model, _ = core.model_and_space(model_name, seed)
    pipe = Pipeline([("preprocess", core.preprocessor()), ("model", model)])
    pipe.set_params(**{f"model__{key}": value for key, value in clean.items()})
    return pipe


def repeated_models_and_predictions(df: pd.DataFrame):
    raw = pd.read_csv(core.OUTDIR / "record_random_raw.csv", encoding="utf-8-sig")
    X, y = df[core.FEATURES], df[core.TARGET]
    rows, fitted_xgb, prediction_rows = [], [], []
    for repetition in range(1, 11):
        seed = core.BASE_SEED + 10000 + repetition
        train_idx, test_idx = train_test_split(np.arange(len(df)), test_size=.20,
                                                shuffle=True, random_state=seed)
        for name in core.MODELS:
            rec = raw[(raw.Repetition == repetition) & (raw.Model == name)].iloc[0]
            clean_params = json.loads(rec.Best_params)
            pipe = pipeline_from_clean_params(name, seed, clean_params)

            # Training-set points in Figure 2 must be genuine out-of-fold (OOF)
            # predictions. Each record is predicted only by a fold model that did
            # not contain that record. Hyperparameters are the training-only
            # Bayesian-optimization result already stored for this repetition.
            cv = KFold(n_splits=5, shuffle=True, random_state=seed + 1000)
            train_oof_pred = cross_val_predict(
                pipe,
                X.iloc[train_idx],
                y.iloc[train_idx],
                cv=cv,
                method="predict",
                n_jobs=1,
            )

            # Test predictions come from the final model refitted on the complete
            # training subset after hyperparameters have been fixed.
            pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
            test_pred = pipe.predict(X.iloc[test_idx])
            rows.append({
                "Repetition": repetition, "Seed": seed, "Model": name,
                "Train_idx": train_idx, "Test_idx": test_idx,
                "Train_observed": y.iloc[train_idx].to_numpy(),
                "Train_OOF_predicted": np.asarray(train_oof_pred),
                "Test_observed": y.iloc[test_idx].to_numpy(),
                "Test_predicted": np.asarray(test_pred),
                "Train_OOF_R2": r2_score(y.iloc[train_idx], train_oof_pred),
                "Train_OOF_RMSE": math.sqrt(mean_squared_error(y.iloc[train_idx], train_oof_pred)),
                "Train_OOF_MAE": mean_absolute_error(y.iloc[train_idx], train_oof_pred),
                "Test_R2": r2_score(y.iloc[test_idx], test_pred),
                "Test_RMSE": math.sqrt(mean_squared_error(y.iloc[test_idx], test_pred)),
                "Test_MAE": mean_absolute_error(y.iloc[test_idx], test_pred),
                "Pipeline": pipe,
            })
            for idx, observed, predicted in zip(train_idx, y.iloc[train_idx], train_oof_pred):
                prediction_rows.append({
                    "Repetition": repetition, "Seed": seed, "Model": name,
                    "Split": "Training_OOF", "Row_index": int(idx),
                    "ID": int(df.iloc[idx]["ID"]),
                    "Observed_qe": float(observed), "Predicted_qe": float(predicted),
                })
            for idx, observed, predicted in zip(test_idx, y.iloc[test_idx], test_pred):
                prediction_rows.append({
                    "Repetition": repetition, "Seed": seed, "Model": name,
                    "Split": "Test", "Row_index": int(idx),
                    "ID": int(df.iloc[idx]["ID"]),
                    "Observed_qe": float(observed), "Predicted_qe": float(predicted),
                })
            if name == "XGBoost":
                fitted_xgb.append((repetition, pipe, train_idx, test_idx))
    pd.DataFrame(prediction_rows).to_csv(
        DATAOUT / "Figure_2_Training_OOF_and_Test_Predictions.csv",
        index=False, encoding="utf-8-sig")
    return rows, fitted_xgb


def summary(rows) -> pd.DataFrame:
    records = []
    for name in core.MODELS:
        block = [row for row in rows if row["Model"] == name]
        record = {"Model": name}
        for split in ("Train_OOF", "Test"):
            for metric in ("R2", "RMSE", "MAE"):
                values = np.asarray([row[f"{split}_{metric}"] for row in block], float)
                record[f"{split}_{metric}_mean"] = values.mean()
                record[f"{split}_{metric}_SD"] = values.std(ddof=1)
        records.append(record)
    out = pd.DataFrame(records)
    out.to_csv(DATAOUT / "Repeated_Record_Level_8to2_Model_Summary.csv", index=False, encoding="utf-8-sig")

    # Also report metrics calculated once from all plotted OOF/test points.
    pooled = []
    for name in core.MODELS:
        block = [row for row in rows if row["Model"] == name]
        for split, pred_key in (("Training_OOF", "Train_OOF_predicted"),
                                ("Test", "Test_predicted")):
            obs_key = "Train_observed" if split == "Training_OOF" else "Test_observed"
            observed = np.concatenate([row[obs_key] for row in block])
            predicted = np.concatenate([row[pred_key] for row in block])
            pooled.append({
                "Model": name, "Split": split, "n_plotted_predictions": len(observed),
                "R2": r2_score(observed, predicted),
                "RMSE_mg_g": math.sqrt(mean_squared_error(observed, predicted)),
                "MAE_mg_g": mean_absolute_error(observed, predicted),
            })
    pd.DataFrame(pooled).to_csv(
        DATAOUT / "Figure_2_Pooled_OOF_and_Test_Metrics.csv",
        index=False, encoding="utf-8-sig")
    return out


def _box_jitter(ax, df: pd.DataFrame, columns, title, colors) -> None:
    long = df[list(columns)].melt(var_name="Feature", value_name="Value")
    sns.boxplot(data=long, x="Feature", y="Value", ax=ax, palette=colors,
                width=.48, linewidth=.8, showfliers=False, hue="Feature",
                legend=False)
    rng = np.random.default_rng(core.BASE_SEED)
    for position, column in enumerate(columns):
        values = df[column].to_numpy(float)
        ax.scatter(position + rng.normal(0, .055, len(values)), values,
                   s=7, color="#27313D", alpha=.40, linewidths=0, zorder=3)
    ax.set_title(title, pad=5)
    ax.set_xlabel("")
    ax.set_ylabel("Range")
    ax.grid(False)


def figure1(df: pd.DataFrame) -> None:
    """Render feature ranges and the 16-predictor Spearman matrix."""
    correlation_columns = core.FEATURES + [core.TARGET]
    correlation = df[correlation_columns].corr(method="spearman")
    labels = [DISPLAY.get(value, value) for value in core.FEATURES] + [r"$q_e$"]

    fig = plt.figure(figsize=(15.2, 7.7), facecolor="white")
    outer = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.12], wspace=.10,
                             left=.045, right=.985, top=.90, bottom=.10)
    left = outer[0].subgridspec(2, 2, wspace=.28, hspace=.36)
    axes = [fig.add_subplot(left[i, j]) for i in range(2) for j in range(2)]
    _box_jitter(axes[0], df, ["C", "H", "O", "N"], "Elemental composition",
                ["#A8D5BA", "#E8C99B", "#B5CEE3", "#E2A9A9"])
    _box_jitter(axes[1], df, ["H/C", "O/C", "(O+N)/C"], "Atomic ratios",
                ["#A8D5BA", "#E8C99B", "#B5CEE3"])
    _box_jitter(axes[2], df, ["SSA", "TPV", "APD"], "Pore structure",
                ["#A8D5BA", "#B5CEE3", "#E8C99B"])
    _box_jitter(axes[3], df, ["Temp", "t_res", "C0", "Dose", "PH", "t"],
                "Experimental conditions",
                ["#A8D5BA", "#B5CEE3", "#E8C99B", "#E0A8B5", "#B9D8C2", "#C5B5D9"])
    axes[3].set_xticklabels(["Temp", r"$t_{res}$", r"$C_0$", "Dose", "pH", "t"],
                            rotation=20, ha="right")
    panel(axes[0], "a")

    heatmap_axis = fig.add_subplot(outer[1])
    heatmap = sns.heatmap(
        correlation, ax=heatmap_axis, cmap="RdBu_r", vmin=-1, vmax=1,
        center=0, square=True, annot=True, fmt=".2f",
        annot_kws={"fontsize": 5.8}, xticklabels=labels, yticklabels=labels,
        cbar_kws={"label": "Spearman correlation", "shrink": .91, "pad": .03},
    )
    heatmap_axis.set_title(r"Spearman correlations among predictors and $q_e$", pad=7)
    heatmap_axis.set_xlabel("")
    heatmap_axis.set_ylabel("")
    heatmap_axis.tick_params(axis="x", labelrotation=48, labelsize=8)
    heatmap_axis.tick_params(axis="y", labelrotation=0, labelsize=8)
    heatmap.collections[0].colorbar.ax.tick_params(labelsize=8)
    panel(heatmap_axis, "b")
    fig.suptitle(r"Dataset Feature Ranges and Predictor–$q_e$ Correlation Structure",
                 fontsize=15, fontweight="bold", y=.965)
    save(fig, "Figure_1_Deduplicated_Feature_Ranges_and_Correlation")
    correlation.set_axis(labels, axis=0).set_axis(labels, axis=1).to_csv(
        DATAOUT / "Figure_1_Spearman_Correlations.csv", encoding="utf-8-sig")


def _legacy_representative_repetition_not_used(rows) -> tuple[int, pd.DataFrame]:
    """Select one common split closest to the 10-repeat test-performance centre.

    The distance uses all four models and all three test metrics. Each deviation
    is divided by the across-repeat SD so R2, RMSE and MAE contribute on a
    comparable scale. This deliberately does not select the highest-R2 split.
    """
    metrics = ("Test_R2", "Test_RMSE", "Test_MAE")
    centres = {}
    for name in core.MODELS:
        block = [row for row in rows if row["Model"] == name]
        for metric in metrics:
            values = np.asarray([row[metric] for row in block], float)
            centres[(name, metric)] = (values.mean(), values.std(ddof=1))

    audit = []
    for repetition in range(1, 11):
        squared_z = []
        for name in core.MODELS:
            row = next(item for item in rows
                       if item["Repetition"] == repetition and item["Model"] == name)
            for metric in metrics:
                mean, sd = centres[(name, metric)]
                squared_z.append(((row[metric] - mean) / sd) ** 2 if sd > 0 else 0.0)
        audit.append({
            "Repetition": repetition,
            "Seed": next(item["Seed"] for item in rows if item["Repetition"] == repetition),
            "Standardized_distance_to_10_repeat_mean": math.sqrt(np.mean(squared_z)),
        })
    audit_df = pd.DataFrame(audit).sort_values(
        "Standardized_distance_to_10_repeat_mean", kind="stable").reset_index(drop=True)
    representative = int(audit_df.iloc[0]["Repetition"])
    audit_df["Selected_as_representative"] = audit_df["Repetition"].eq(representative)
    audit_df.to_csv(DATAOUT / "Figure_2_Representative_Split_Selection.csv",
                    index=False, encoding="utf-8-sig")
    return representative, audit_df


def figure2(rows, stats: pd.DataFrame) -> None:
    # Main Figure 2 uses all ten repeated OOF/test predictions, as requested.
    selected_rows = rows
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2), constrained_layout=True)
    all_values = np.concatenate([np.r_[row["Train_observed"], row["Train_OOF_predicted"],
                                            row["Test_observed"], row["Test_predicted"]]
                                 for row in selected_rows])
    lim = max(1.0, np.nanmax(all_values) * 1.04)
    for i, (ax, name) in enumerate(zip(axes.flat, core.MODELS)):
        block = [row for row in selected_rows if row["Model"] == name]
        train_y = np.concatenate([row["Train_observed"] for row in block])
        train_p = np.concatenate([row["Train_OOF_predicted"] for row in block])
        test_y = np.concatenate([row["Test_observed"] for row in block])
        test_p = np.concatenate([row["Test_predicted"] for row in block])
        ax.scatter(train_y, train_p, s=13, color=TEAL, alpha=.20, edgecolors="none",
                   label="Training OOF")
        ax.scatter(test_y, test_p, s=38, color=ORANGE, alpha=.65, edgecolors="white",
                   linewidths=.30, label="Held-out test")
        ax.plot([0, lim], [0, lim], color="black", lw=1.45)
        slope, intercept = np.polyfit(test_y, test_p, 1)
        ax.plot([0, lim], [intercept, intercept + slope * lim], color="#C25200", lw=1.25)
        s = stats.set_index("Model").loc[name]
        ax.text(.05, .78,
                f"Train OOF (mean ± SD)\n"
                f"R²={s.Train_OOF_R2_mean:.3f} ± {s.Train_OOF_R2_SD:.3f}\n"
                f"RMSE={s.Train_OOF_RMSE_mean:.2f} ± {s.Train_OOF_RMSE_SD:.2f}\n"
                f"MAE={s.Train_OOF_MAE_mean:.2f} ± {s.Train_OOF_MAE_SD:.2f}",
                transform=ax.transAxes, color="#087D79", fontsize=9.5,
                fontweight="bold", va="top")
        ax.text(.58, .08,
                f"Test (mean ± SD)\n"
                f"R²={s.Test_R2_mean:.3f} ± {s.Test_R2_SD:.3f}\n"
                f"RMSE={s.Test_RMSE_mean:.2f} ± {s.Test_RMSE_SD:.2f}\n"
                f"MAE={s.Test_MAE_mean:.2f} ± {s.Test_MAE_SD:.2f}",
                transform=ax.transAxes, color="#B14E00", fontsize=9.5,
                fontweight="bold", va="bottom")
        ax.set(xlim=(0, lim), ylim=(0, lim), title=name,
               xlabel=r"Measured $q_e$ (mg g$^{-1}$)",
               ylabel=r"Predicted $q_e$ (mg g$^{-1}$)")
        ax.grid(False)
        panel(ax, chr(97 + i), parens=True)
    axes.flat[0].legend(loc="upper left", frameon=True, fontsize=8.8)
    fig.suptitle(r"Measured versus Predicted $q_e$ Values",
                 fontsize=17, fontweight="bold")
    save(fig, "Figure_2_Repeated_Record_Level_8to2_Model_Comparison")


def _legacy_figure2_boxplots_not_used(rows, representative: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.4), constrained_layout=True)
    metric_specs = [
        ("Test_R2", r"$R^2$", r"Test $R^2$"),
        ("Test_RMSE", "RMSE", r"Test RMSE (mg g$^{-1}$)"),
        ("Test_MAE", "MAE", r"Test MAE (mg g$^{-1}$)"),
    ]
    rng = np.random.default_rng(core.BASE_SEED + 22000)
    for j, (ax, (metric, title, ylabel)) in enumerate(zip(axes, metric_specs)):
        values_by_model = [
            np.asarray([row[metric] for row in rows if row["Model"] == name], float)
            for name in core.MODELS
        ]
        boxes = ax.boxplot(
            values_by_model, positions=np.arange(1, len(core.MODELS) + 1), widths=.58,
            patch_artist=True, showmeans=True,
            medianprops=dict(color="black", linewidth=1.4),
            meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black",
                           markersize=5),
            whiskerprops=dict(color="#59636E"), capprops=dict(color="#59636E"),
            flierprops=dict(marker="o", markersize=0),
        )
        for patch_box, name in zip(boxes["boxes"], core.MODELS):
            patch_box.set_facecolor(MODEL_COLORS[name])
            patch_box.set_alpha(.55)
        for x, (name, values) in enumerate(zip(core.MODELS, values_by_model), 1):
            jitter = rng.uniform(-.10, .10, size=len(values))
            ax.scatter(np.full(len(values), x) + jitter, values, s=24,
                       color=MODEL_COLORS[name], alpha=.70, edgecolors="white",
                       linewidths=.30, zorder=3)
            representative_value = next(
                row[metric] for row in rows
                if row["Model"] == name and row["Repetition"] == representative)
            ax.scatter(x, representative_value, marker="*", s=115, color="#222222",
                       edgecolors="white", linewidths=.55, zorder=5,
                       label="Representative split" if x == 1 else None)
        ax.set_xticks(np.arange(1, len(core.MODELS) + 1), core.MODELS)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="white")
        panel(ax, chr(97 + j))
    axes[0].legend(loc="best", frameon=True, fontsize=9)
    fig.suptitle("Test Performance across 10 Repeated Splits",
                 fontsize=17, fontweight="bold")
    save(fig, "Figure_2_Repeated_Record_Level_8to2_Metric_Boxplots")


def figure3(rows) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 9.0), constrained_layout=True)
    residuals = {}
    for i, (ax, name) in enumerate(zip(axes.flat[:4], core.MODELS)):
        block = [row for row in rows if row["Model"] == name]
        obs = np.concatenate([row["Test_observed"] for row in block])
        pred = np.concatenate([row["Test_predicted"] for row in block])
        res = obs - pred
        residuals[name] = res
        ax.scatter(obs, res, s=27, color=ORANGE, alpha=.70, edgecolors="white",
                   linewidths=.25, label="Held-out test predictions")
        ax.axhline(0, color="black", ls="--", lw=1.1)
        ax.set(title=name, xlabel=r"Measured $q_e$ (mg g$^{-1}$)",
               ylabel="Residual (measured − predicted)")
        ax.grid(color="#DCE3EB", linewidth=.65)
        ax.legend(loc="upper left", frameon=True, fontsize=8.7)
        panel(ax, chr(97 + i))
    ax = axes.flat[4]
    lo = min(values.min() for values in residuals.values())
    hi = max(values.max() for values in residuals.values())
    grid = np.linspace(lo - 2, hi + 2, 350)
    for name, values in residuals.items():
        ax.plot(grid, gaussian_kde(values)(grid), lw=2, color=MODEL_COLORS[name], label=name)
    ax.axvline(0, color="black", ls="--", lw=1)
    ax.set(title="Repeated test residual density", xlabel=r"Residual (mg g$^{-1}$)", ylabel="Density")
    ax.legend(frameon=False); ax.grid(color="#DCE3EB", linewidth=.65); panel(ax, "e")
    ax = axes.flat[5]
    for name, values in residuals.items():
        errors = np.sort(np.abs(values))
        ax.plot(errors, np.arange(1, len(errors) + 1) / len(errors), lw=2,
                color=MODEL_COLORS[name], label=name)
    ax.set(title="Absolute-error CDF on repeated test sets",
           xlabel=r"Absolute error (mg g$^{-1}$)", ylabel="Cumulative probability")
    ax.legend(frameon=False); ax.grid(color="#DCE3EB", linewidth=.65); panel(ax, "f")
    fig.suptitle("Residual and Error Diagnostics: 10 Repeated Record-Level 8:2 Splits",
                 fontsize=17, fontweight="bold")
    save(fig, "Figure_3_Repeated_Record_Level_8to2_Residual_Diagnostics")


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    ordered = np.sort(np.asarray(scores, float))
    rank = min(len(ordered), int(math.ceil((len(ordered) + 1) * (1 - alpha))))
    return float(ordered[rank - 1])


def fold_prediction_sd(df, fit_idx, cal_idx, test_idx, params, seed):
    X, y = df[core.FEATURES], df[core.TARGET]
    cv = KFold(n_splits=5, shuffle=True, random_state=seed + 1000)
    cal_predictions, test_predictions = [], []
    fit_idx = np.asarray(fit_idx)
    for fold_train, _ in cv.split(fit_idx):
        pipe = pipeline_from_clean_params("XGBoost", seed, params)
        actual_train = fit_idx[fold_train]
        pipe.fit(X.iloc[actual_train], y.iloc[actual_train])
        cal_predictions.append(pipe.predict(X.iloc[cal_idx]))
        test_predictions.append(pipe.predict(X.iloc[test_idx]))
    return np.std(cal_predictions, axis=0, ddof=1), np.std(test_predictions, axis=0, ddof=1)


def generate_record_level_conformal(df: pd.DataFrame, n_iter: int = 100):
    summary_path = DATAOUT / "Record_Level_Conformal_Repetitions.csv"
    bounds_path = DATAOUT / "Record_Level_Conformal_Interval_Bounds.csv"
    best_path = DATAOUT / "Record_Level_Conformal_Best_Parameters.csv"
    completed = set()
    if best_path.exists():
        completed = set(pd.read_csv(best_path, encoding="utf-8-sig").Repetition.astype(int))
    X, y = df[core.FEATURES], df[core.TARGET]
    for repetition in range(1, 11):
        if repetition in completed:
            continue
        seed = core.BASE_SEED + 10000 + repetition
        train_idx, test_idx = train_test_split(np.arange(len(df)), test_size=.20,
                                                shuffle=True, random_state=seed)
        fit_idx, cal_idx = train_test_split(train_idx, test_size=.25, shuffle=True,
                                            random_state=seed + 5000)
        search = core.bayesian_search("XGBoost", seed + 7000, X.iloc[fit_idx], y.iloc[fit_idx],
                                     KFold(n_splits=5, shuffle=True, random_state=seed + 8000),
                                     None, n_iter)
        clean = {key.replace("model__", ""): value for key, value in search.best_params_.items()}
        model = search.best_estimator_
        cal_pred = model.predict(X.iloc[cal_idx])
        test_pred = model.predict(X.iloc[test_idx])
        sigma_cal, sigma_test = fold_prediction_sd(df, fit_idx, cal_idx, test_idx, clean, seed + 7000)
        median_sigma = max(float(np.median(sigma_cal)), 1e-12)
        scale_cal = 1 + sigma_cal / median_sigma
        scale_test = 1 + sigma_test / median_sigma
        summary_rows, bound_rows = [], []
        for method, a_cal, a_test in [
            ("Standard split conformal", np.ones(len(cal_idx)), np.ones(len(test_idx))),
            ("Uncertainty-scaled split conformal", scale_cal, scale_test),
        ]:
            scores = np.abs(y.iloc[cal_idx].to_numpy() - cal_pred) / a_cal
            for alpha in (.10, .05):
                q = conformal_quantile(scores, alpha)
                lower = np.maximum(0, test_pred - q * a_test)
                upper = test_pred + q * a_test
                covered = (y.iloc[test_idx].to_numpy() >= lower) & (y.iloc[test_idx].to_numpy() <= upper)
                summary_rows.append({
                    "Repetition": repetition, "Method": method, "Alpha": alpha,
                    "Fit_n": len(fit_idx), "Calibration_n": len(cal_idx), "Test_n": len(test_idx),
                    "Coverage": covered.mean(), "Mean_width_mg_g": np.mean(upper - lower),
                    "Median_width_mg_g": np.median(upper - lower),
                    "Test_R2": r2_score(y.iloc[test_idx], test_pred),
                    "Test_RMSE_mg_g": math.sqrt(mean_squared_error(y.iloc[test_idx], test_pred)),
                })
                for pos, idx in enumerate(test_idx):
                    bound_rows.append({
                        "Repetition": repetition, "Method": method, "Alpha": alpha,
                        "ID": int(df.iloc[idx].ID),
                        "Observed_qe": float(y.iloc[idx]), "Predicted_qe": float(test_pred[pos]),
                        "Lower": float(lower[pos]), "Upper": float(upper[pos]),
                        "Covered": bool(covered[pos]),
                    })
        pd.DataFrame(summary_rows).to_csv(summary_path, mode="a", header=not summary_path.exists(),
                                          index=False, encoding="utf-8-sig")
        pd.DataFrame(bound_rows).to_csv(bounds_path, mode="a", header=not bounds_path.exists(),
                                        index=False, encoding="utf-8-sig")
        pd.DataFrame([{"Repetition": repetition, "Seed": seed,
                       "Best_inner_CV_R2": search.best_score_,
                       "Best_params": json.dumps(clean, sort_keys=True)}]).to_csv(
                           best_path, mode="a", header=not best_path.exists(),
                           index=False, encoding="utf-8-sig")
        print(f"Conformal repetition {repetition}/10 completed", flush=True)
    return (pd.read_csv(summary_path, encoding="utf-8-sig"),
            pd.read_csv(bounds_path, encoding="utf-8-sig"))


def wilson_interval(covered: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return np.nan, np.nan
    p = covered / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def _legacy_grouped_figure4_not_used(conformal, bounds) -> None:
    """Historical renderer retained for audit only; not called by this release."""
    grouped_data = OUT / "grouped_conformal"
    conformal = pd.read_csv(grouped_data / "Grouped_Conformal_Repetitions.csv",
                            encoding="utf-8-sig").rename(columns={
                                "Empirical_coverage": "Coverage",
                                "Point_R2": "Test_R2",
                            })
    bounds = pd.read_csv(grouped_data / "Grouped_Conformal_Interval_Bounds.csv",
                         encoding="utf-8-sig")
    agg = conformal.groupby(["Method", "Alpha"]).agg(
        Coverage_mean=("Coverage", "mean"), Coverage_SD=("Coverage", "std"),
        Width_mean=("Mean_width_mg_g", "mean"), Width_SD=("Mean_width_mg_g", "std")
    ).reset_index()
    agg.to_csv(DATAOUT / "Grouped_Conformal_Summary_for_Figure_4.csv",
               index=False, encoding="utf-8-sig")
    methods = ["Standard split conformal", "Uncertainty-scaled split conformal"]
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2), constrained_layout=True)
    x = np.arange(2); width = .34
    for j, alpha in enumerate((.10, .05)):
        block = agg[np.isclose(agg.Alpha, alpha)].set_index("Method")
        values = [block.loc[method, "Coverage_mean"] for method in methods]
        errors = [block.loc[method, "Coverage_SD"] for method in methods]
        bars = axes[0, 0].bar(x + (j - .5) * width, values, width, yerr=errors,
                              capsize=3, color=[BLUE, RED][j], edgecolor="white",
                              label=f"{int((1-alpha)*100)}% interval")
        for bar, value in zip(bars, values):
            axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + .012,
                            f"{value:.3f}", ha="center", fontsize=9, fontweight="bold")
        axes[0, 0].axhline(1-alpha, color=[BLUE, RED][j], ls="--", lw=1)
    axes[0, 0].set_xticks(x, ["Standard", "Uncertainty-scaled"])
    axes[0, 0].set_ylim(0, 1.18); axes[0, 0].set_ylabel("Empirical coverage")
    axes[0, 0].set_title("Coverage across 10 system-grouped evaluations")
    axes[0, 0].legend(loc="lower right"); axes[0, 0].grid(axis="y", color="#DCE3EB"); panel(axes[0, 0], "a")
    for j, alpha in enumerate((.10, .05)):
        block = agg[np.isclose(agg.Alpha, alpha)].set_index("Method")
        values = [block.loc[method, "Width_mean"] for method in methods]
        errors = [block.loc[method, "Width_SD"] for method in methods]
        bars = axes[0, 1].bar(x + (j - .5) * width, values, width, yerr=errors,
                              capsize=3, color=[BLUE, RED][j], edgecolor="white",
                              label=f"{int((1-alpha)*100)}% interval")
        for bar, value in zip(bars, values):
            axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + .7,
                            f"{value:.1f}", ha="center", fontsize=9, fontweight="bold")
    axes[0, 1].set_xticks(x, ["Standard", "Uncertainty-scaled"])
    axes[0, 1].set_ylabel(r"Mean interval width (mg g$^{-1}$)")
    axes[0, 1].set_title("Average interval width across grouped evaluations")
    axes[0, 1].legend(loc="upper left"); axes[0, 1].grid(axis="y", color="#DCE3EB"); panel(axes[0, 1], "b")

    # Panel c: coverage-width trade-off across all repeated grouped evaluations.
    ax = axes[1, 0]
    series_specs = [
        ("Standard split conformal", .10, BLUE, "o", "Standard 90%"),
        ("Uncertainty-scaled split conformal", .10, "#2676A5", "^", "Scaled 90%"),
        ("Standard split conformal", .05, RED, "o", "Standard 95%"),
        ("Uncertainty-scaled split conformal", .05, "#9F2F28", "^", "Scaled 95%"),
    ]
    for method, alpha, color, marker, label in series_specs:
        block = conformal[(conformal.Method == method) & np.isclose(conformal.Alpha, alpha)]
        for _, item in block.iterrows():
            covered_n = int(round(float(item.Coverage) * int(item.Test_n)))
            ci_low, ci_high = wilson_interval(covered_n, int(item.Test_n))
            ax.vlines(item.Mean_width_mg_g, ci_low, ci_high, color=color,
                      alpha=.18, linewidth=.8, zorder=1)
        ax.scatter(block.Mean_width_mg_g, block.Coverage, s=42, color=color,
                   marker=marker, alpha=.78, edgecolors="white", linewidths=.45,
                   label=label, zorder=3)
    ax.axhline(.90, color=BLUE, ls="--", lw=.9, alpha=.65)
    ax.axhline(.95, color=RED, ls="--", lw=.9, alpha=.65)
    ax.set(title="Coverage–width trade-off across grouped evaluations",
           xlabel=r"Mean interval width (mg g$^{-1}$)", ylabel="Empirical coverage")
    ax.set_ylim(max(0, conformal.Coverage.min() - .12), 1.04)
    ax.grid(color="#E3E9F0", linewidth=.65)
    ax.legend(loc="lower right", frameon=True, fontsize=8.3, ncol=2)
    panel(ax, "c")

    # Select a typical (not best) 95% scaled-conformal grouped repetition for d.
    selection = conformal[(conformal.Method == "Uncertainty-scaled split conformal") &
                          np.isclose(conformal.Alpha, .05)].copy()
    cov_sd = max(float(selection.Coverage.std(ddof=1)), 1e-12)
    width_sd = max(float(selection.Mean_width_mg_g.std(ddof=1)), 1e-12)
    selection["Distance_to_mean"] = np.sqrt(
        ((selection.Coverage - selection.Coverage.mean()) / cov_sd) ** 2 +
        ((selection.Mean_width_mg_g - selection.Mean_width_mg_g.mean()) / width_sd) ** 2)
    representative = int(selection.sort_values("Distance_to_mean", kind="stable").iloc[0].Repetition)
    selection["Selected_for_panel_d"] = selection.Repetition.eq(representative)
    selection.to_csv(DATAOUT / "Figure_4_Grouped_Representative_Selection.csv",
                     index=False, encoding="utf-8-sig")
    rep = bounds[(bounds.Repetition == representative) &
                 (bounds.Method == "Uncertainty-scaled split conformal") &
                 np.isclose(bounds.Alpha, .05)].copy()
    obs, pred = rep.Observed_qe.to_numpy(), rep.Predicted_qe.to_numpy()
    lower, upper = rep.Lower.to_numpy(), rep.Upper.to_numpy()
    ax = axes[1, 1]
    order = np.argsort(obs); xx = np.arange(len(obs))
    ax.fill_between(xx, lower[order], upper[order], color="#9DD0EB", alpha=.46,
                    label="95% interval", zorder=1)
    ax.plot(xx, lower[order], color="#7DB9DC", lw=.75, alpha=.75, zorder=2)
    ax.plot(xx, upper[order], color="#7DB9DC", lw=.75, alpha=.75, zorder=2)
    ax.plot(xx, pred[order], color="#1769AA", lw=2.2, label="XGBoost prediction", zorder=3)
    ax.scatter(xx, obs[order], color="#D9472B", s=30, edgecolors="white",
               linewidths=.45, zorder=4, label="Measured value")
    ax.set_xlim(-.5, len(xx) - .5)
    ax.set_ylim(bottom=0)
    ax.set(title="Sorted grouped-test prediction intervals",
           xlabel=r"Grouped-test samples sorted by measured $q_e$",
           ylabel=r"$q_e$ (mg g$^{-1}$)")
    ax.grid(color="#E3E9F0", linewidth=.65)
    panel(ax, "d"); ax.legend(loc="upper left", frameon=True, fontsize=8.8)
    fig.suptitle("XGBoost Uncertainty-Scaled Conformal Prediction Intervals",
                 fontsize=17, fontweight="bold")
    save(fig, "Figure_4_XGBoost_System_Grouped_Conformal_Prediction")


def xgb_shap(pipe, X: pd.DataFrame) -> np.ndarray:
    transformed = pipe.named_steps["preprocess"].transform(X)
    return pipe.named_steps["model"].get_booster().predict(DMatrix(transformed), pred_contribs=True)[:, :-1]


def _legacy_repeated_shap_figure_not_used(df, fitted_xgb) -> None:
    """Historical pooled-SHAP renderer; the main workflow does not call it."""
    shap_blocks, raw_blocks = [], []
    for _, pipe, _, test_idx in fitted_xgb:
        Xtest = df[core.FEATURES].iloc[test_idx]
        shap_blocks.append(xgb_shap(pipe, Xtest))
        raw_blocks.append(Xtest.to_numpy(float))
    shap_values = np.vstack(shap_blocks)
    raw_values = np.vstack(raw_blocks)
    importance = np.abs(shap_values).mean(axis=0)
    order = np.argsort(importance)
    pd.DataFrame({"Feature": core.FEATURES, "Repeated_mean_abs_SHAP": importance}).sort_values(
        "Repeated_mean_abs_SHAP", ascending=False).to_csv(
            DATAOUT / "Repeated_Record_Level_XGBoost_SHAP_Importance.csv", index=False, encoding="utf-8-sig")
    fig = plt.figure(figsize=(12.8, 7.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.65, 1.0], wspace=.22,
                          left=.07, right=.98, top=.86, bottom=.10)
    ax = fig.add_subplot(gs[0, 0]); top = ax.twiny(); rng = np.random.default_rng(core.BASE_SEED)
    # Keep the pale-pink importance bars behind the SHAP points even though
    # they use a separate top x-axis.
    top.set_zorder(0)
    ax.set_zorder(1)
    top.patch.set_facecolor(BG)
    top.patch.set_alpha(1)
    ax.patch.set_alpha(0)
    for row, idx in enumerate(order):
        values = shap_values[:, idx]; raw = raw_values[:, idx]
        lo, hi = np.nanpercentile(raw, [5, 95])
        scaled = np.clip((raw - lo) / (hi - lo + 1e-12), 0, 1)
        ax.scatter(values, row + rng.normal(0, .075, len(values)), c=scaled,
                   cmap="plasma", vmin=0, vmax=1, s=20, alpha=.78,
                   edgecolors="none", zorder=4)
    top.barh(np.arange(len(order)), importance[order], height=.72,
             color=BAR, alpha=.76, zorder=1)
    top.set_xlabel("Mean(|SHAP value|) across 10 repeats"); top.set_xlim(left=0)
    ax.axvline(0, color="#555", lw=1)
    ax.set_yticks(np.arange(len(order)), [f"{DISPLAY.get(core.FEATURES[i], core.FEATURES[i])} ({importance[i]:.3f})" for i in order])
    ax.set_xlabel(r"SHAP value (impact on predicted $q_e$, mg g$^{-1}$)")
    ax.grid(axis="y", color="#DCE3EB"); panel(ax, "a")
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap="plasma"), ax=ax, pad=.02, fraction=.035)
    cb.set_ticks([0, 1], labels=["Low", "High"]); cb.set_label("Feature value")
    groups = {
        "Pyrolysis conditions": ["Temp", "t_res"],
        "Pore structure": ["SSA", "TPV", "APD"],
        "Elemental composition and ratios": ["C", "H", "O", "N", "H/C", "O/C", "(O+N)/C"],
        "Adsorption conditions": ["C0", "Dose", "PH", "t"],
    }
    group_values = [sum(importance[core.FEATURES.index(feature)] for feature in features)
                    for features in groups.values()]
    ax2 = fig.add_subplot(gs[0, 1])
    wedges, _, _ = ax2.pie(group_values, autopct="%1.1f%%", startangle=110,
                            colors=["#4C78A8", "#F58518", "#54A24B", "#E45756"],
                            wedgeprops=dict(edgecolor="white"),
                            textprops=dict(fontsize=10, fontweight="bold"))
    ax2.set_title("Feature group\ncontribution")
    ax2.legend(wedges, [f"{name}: {100*value/sum(group_values):.1f}%"
                        for name, value in zip(groups, group_values)],
               loc="upper center", bbox_to_anchor=(.5, -.02), frameon=False, fontsize=8.5)
    panel(ax2, "b")
    fig.suptitle("XGBoost SHAP Analysis: 10 Repeated Record-Level 8:2 Splits",
                 fontsize=17, fontweight="bold", y=.985)
    save(fig, "Figure_5_Repeated_Record_Level_8to2_XGBoost_SHAP")


def _legacy_repeated_pdp_figure_not_used(df, fitted_xgb) -> None:
    """Historical repeated-PDP renderer; final PDPs use one all-data model."""
    selected = ["SSA", "Temp", "H/C", "APD", "t_res", "PH", "Dose", "t"]
    fig, axes = plt.subplots(2, 4, figsize=(12.8, 5.5), constrained_layout=True)
    rows = []
    for i, (ax, feature) in enumerate(zip(axes.flat, selected)):
        global_values = df[feature].to_numpy(float)
        low, high = np.nanpercentile(global_values, [5, 95])
        grid = np.linspace(low, high, 30)
        repeat_curves = []
        for repetition, pipe, train_idx, _ in fitted_xgb:
            background = df[core.FEATURES].iloc[train_idx].copy()
            curve = []
            for value in grid:
                changed = background.copy(); changed[feature] = value
                curve.append(float(np.mean(pipe.predict(changed))))
            repeat_curves.append(curve)
        repeat_curves = np.asarray(repeat_curves)
        mean_curve = repeat_curves.mean(axis=0)
        sd_curve = repeat_curves.std(axis=0, ddof=1)
        for grid_value, mean_value, sd_value in zip(grid, mean_curve, sd_curve):
            rows.append({"Feature": feature, "Grid": grid_value,
                         "Mean_predicted_qe": mean_value, "SD_predicted_qe": sd_value})
        ax.plot(grid, mean_curve, color=PURPLE, lw=2)
        ax.fill_between(grid, mean_curve - sd_curve, mean_curve + sd_curve,
                        color="#DCC6E8", alpha=.58, label="Mean ± SD")
        rug_y = ax.get_ylim()[0]
        ax.plot(np.clip(global_values, grid.min(), grid.max()),
                np.full_like(global_values, rug_y), "|", color="#555", alpha=.30, markersize=5)
        label = DISPLAY.get(feature, feature)
        ax.set_xlim(grid.min(), grid.max()); ax.set_title(label)
        ax.set_xlabel(PDP_XLABEL.get(feature, label))
        if i % 4 == 0:
            ax.set_ylabel(r"Mean predicted $q_e$ (mg g$^{-1}$)")
        ax.grid(False)
        # Put panel labels immediately above the axes so they cannot collide
        # with the vertical y-axis title on the first column.
        ax.text(.0, 1.055, chr(97 + i), transform=ax.transAxes,
                fontsize=14, fontweight="bold", va="bottom")
        if i == 0:
            ax.legend(loc="best", frameon=False, fontsize=8.5)
    pd.DataFrame(rows).to_csv(DATAOUT / "Repeated_Record_Level_XGBoost_8_PDP.csv",
                               index=False, encoding="utf-8-sig")
    fig.suptitle("Key Partial Dependence Plots: 10 Repeated Record-Level 8:2 Splits",
                 fontsize=17, fontweight="bold")
    save(fig, "Figure_6_Repeated_Record_Level_8to2_XGBoost_Key_8_PDP")


def _legacy_supplementary_scatter_matrix_not_used(df: pd.DataFrame) -> None:
    features = ["SSA", "Temp", "C", "t"]
    fig, axes = plt.subplots(4, 4, figsize=(10.5, 10.0), constrained_layout=True)
    for row, y_feature in enumerate(features):
        for col, x_feature in enumerate(features):
            ax = axes[row, col]
            if row == col:
                ax.hist(df[x_feature].to_numpy(float), bins=15, color="#4D95C2",
                        alpha=.88, edgecolor="white", linewidth=.35)
            else:
                ax.scatter(df[x_feature], df[y_feature], s=14, facecolors="none",
                           edgecolors="#2F86BD", linewidths=.55, alpha=.68)
            ax.grid(False)
            if row == len(features) - 1:
                ax.set_xlabel(PDP_XLABEL.get(x_feature, x_feature), fontsize=9)
            else:
                ax.set_xticklabels([])
            if col == 0:
                ax.set_ylabel(PDP_XLABEL.get(y_feature, y_feature), fontsize=9)
            else:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=8)
    fig.suptitle("Scatter Matrix of Selected Input Features",
                 fontsize=16, fontweight="bold")
    save_supp(fig, "Figure_S1_Scatter_Matrix_Selected_Features_No_Grid")


def _legacy_supplementary_complete_pdp_not_used(df: pd.DataFrame, fitted_xgb) -> None:
    features = core.FEATURES
    fig, axes = plt.subplots(4, 4, figsize=(12.8, 11.0), constrained_layout=True)
    output_rows = []
    for i, (ax, feature) in enumerate(zip(axes.flat, features)):
        global_values = df[feature].to_numpy(float)
        low, high = np.nanpercentile(global_values, [5, 95])
        grid = np.linspace(low, high, 30)
        repeat_curves = []
        for repetition, pipe, train_idx, _ in fitted_xgb:
            background = df[core.FEATURES].iloc[train_idx].copy()
            curve = []
            for value in grid:
                changed = background.copy()
                changed[feature] = value
                curve.append(float(np.mean(pipe.predict(changed))))
            repeat_curves.append(curve)
        repeat_curves = np.asarray(repeat_curves)
        mean_curve = repeat_curves.mean(axis=0)
        sd_curve = repeat_curves.std(axis=0, ddof=1)
        for grid_value, mean_value, sd_value in zip(grid, mean_curve, sd_curve):
            output_rows.append({"Feature": feature, "Grid": grid_value,
                                "Mean_predicted_qe": mean_value,
                                "SD_predicted_qe": sd_value})
        ax.plot(grid, mean_curve, color=PURPLE, lw=1.8)
        ax.fill_between(grid, mean_curve - sd_curve, mean_curve + sd_curve,
                        color="#DCC6E8", alpha=.55)
        rug_y = ax.get_ylim()[0]
        ax.plot(np.clip(global_values, grid.min(), grid.max()),
                np.full_like(global_values, rug_y), "|", color="#555",
                alpha=.25, markersize=4)
        label = DISPLAY.get(feature, feature)
        ax.set_xlim(grid.min(), grid.max())
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.set_xlabel(PDP_XLABEL.get(feature, label), fontsize=8.5)
        if i % 4 == 0:
            ax.set_ylabel(r"Mean predicted $q_e$ (mg g$^{-1}$)", fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        ax.grid(False)
    pd.DataFrame(output_rows).to_csv(
        DATAOUT / "Supplementary_Complete_XGBoost_16_PDP.csv",
        index=False, encoding="utf-8-sig")
    fig.suptitle("Complete Partial Dependence Plots",
                 fontsize=16, fontweight="bold")
    save_supp(fig, "Figure_S2_Complete_XGBoost_16_PDP_No_Grid")


def _legacy_supplementary_robustness_not_used() -> None:
    protocols = [
        ("Record-level\n10×8:2", core.OUTDIR / "record_random_summary.csv"),
        ("System-level\n10×8:2", core.OUTDIR / "system_grouped_summary.csv"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.3), constrained_layout=True)
    for i, (ax, (label, path)) in enumerate(zip(axes, protocols)):
        frame = pd.read_csv(path, encoding="utf-8-sig").set_index("Model").loc[core.MODELS].reset_index()
        ax.bar(frame.Model, frame.R2_mean, yerr=frame.R2_SD,
               color=[MODEL_COLORS[name] for name in frame.Model], alpha=.72,
               capsize=4, edgecolor="white")
        ax.axhline(0, color="black", lw=1)
        ax.set_title(label)
        ax.set_ylabel(r"$R^2$ (mean ± SD)")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(False)
        panel(ax, chr(97 + i))
    fig.suptitle("Performance under Increasingly Strict Validation",
                 fontsize=16, fontweight="bold")
    save_supp(fig, "Figure_S3_Robustness_Across_Validation_Frameworks_No_Grid")


def _legacy_supplementary_shap_stability_not_used() -> None:
    source = OUT / "shap_stability" / "Table_S6_SHAP_Stability_Summary.csv"
    frame = pd.read_csv(source, encoding="utf-8-sig").sort_values("Mean_abs_SHAP_mean")
    fig, ax = plt.subplots(figsize=(7.6, 6.5), constrained_layout=True)
    ax.barh([DISPLAY.get(value, value) for value in frame.Feature],
            frame.Mean_abs_SHAP_mean, xerr=frame.Mean_abs_SHAP_SD,
            color="#78ADD0", alpha=.78, edgecolor="white", capsize=3)
    ax.set_xlabel(r"Mean absolute SHAP value (mg g$^{-1}$)")
    ax.set_title("XGBoost Feature-Importance Stability across Grouped Evaluations")
    ax.grid(False)
    save_supp(fig, "Figure_S4_XGBoost_SHAP_Importance_Stability_No_Grid")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-iter", type=int, default=100)
    args = parser.parse_args()
    df = core.load_data()
    figure1(df)
    rows, fitted_xgb = repeated_models_and_predictions(df)
    stats = summary(rows)
    figure2(rows, stats)
    figure3(rows)
    generate_record_level_conformal(df, args.n_iter)
    print(MAIN)


if __name__ == "__main__":
    main()
