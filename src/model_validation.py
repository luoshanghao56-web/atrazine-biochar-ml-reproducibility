"""Final leakage-aware robustness analysis for the deduplicated 190-record dataset.

This is the definitive revision analysis requested by the reviewers:

1. Ten repeated record-level 8:2 train-test splits. Hyperparameters are selected
   using five-fold CV within each training subset only.
2. Ten repeated 8:2 experimental-system holdouts. Whole System_ID groups are
   held out, and tuning uses five-fold GroupKFold within the training subset.
Every Bayesian search uses 20 random initial evaluations followed by 80
Bayesian-guided evaluations (100 evaluations total). The test/outer fold is
never used for preprocessing, tuning, model selection, or seed selection.
Intermediate CSV files are checkpointed after every completed model fit.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import loguniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from skopt import BayesSearchCV
from skopt.space import Categorical, Integer, Real
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

OUTDIR = ROOT / "outputs" / "validation"
OUTDIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "Temp", "t_res", "SSA", "TPV", "APD", "C", "H", "O", "N",
    "H/C", "O/C", "(O+N)/C", "C0", "Dose", "PH", "t",
]
TARGET = "qe (mg/g)"
MODELS = ["RF", "XGBoost", "GBR", "LightGBM"]
BASE_SEED = 20260912


def load_data() -> pd.DataFrame:
    import prepare_dataset

    released = prepare_dataset.load_released_dataset()
    df, _ = prepare_dataset.standardize_atomic_ratios(released)
    required = FEATURES + [TARGET, "ID", "System_ID"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    for col in FEATURES + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="raise")
    if df[required].isna().any().any():
        raise ValueError("Modeling, target, or grouping columns contain missing values")
    if df[FEATURES].duplicated().any():
        raise ValueError("Exact 16-predictor duplicates remain in the final dataset")
    return df


def preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer([("numeric", numeric, FEATURES)], remainder="drop")


def model_and_space(name: str, seed: int):
    if name == "RF":
        model = RandomForestRegressor(random_state=seed, n_jobs=1)
        space = {
            "model__n_estimators": Integer(150, 700),
            "model__max_depth": Integer(4, 24),
            "model__min_samples_split": Integer(2, 16),
            "model__min_samples_leaf": Integer(1, 8),
            "model__max_features": Real(0.35, 1.0),
        }
    elif name == "XGBoost":
        model = XGBRegressor(
            objective="reg:squarederror", random_state=seed, n_jobs=1,
            tree_method="hist", verbosity=0,
        )
        space = {
            "model__n_estimators": Integer(120, 700),
            "model__learning_rate": Real(0.01, 0.18, prior="log-uniform"),
            "model__max_depth": Integer(2, 9),
            "model__min_child_weight": Integer(1, 12),
            "model__subsample": Real(0.60, 1.0),
            "model__colsample_bytree": Real(0.60, 1.0),
            "model__reg_alpha": Real(1e-6, 10.0, prior="log-uniform"),
            "model__reg_lambda": Real(0.05, 25.0, prior="log-uniform"),
            "model__gamma": Real(0.0, 5.0),
        }
    elif name == "GBR":
        model = GradientBoostingRegressor(random_state=seed)
        space = {
            "model__n_estimators": Integer(100, 600),
            "model__learning_rate": Real(0.01, 0.18, prior="log-uniform"),
            "model__max_depth": Integer(2, 7),
            "model__min_samples_split": Integer(2, 16),
            "model__min_samples_leaf": Integer(1, 8),
            "model__subsample": Real(0.60, 1.0),
            "model__max_features": Real(0.45, 1.0),
        }
    elif name == "LightGBM":
        model = LGBMRegressor(
            objective="regression", random_state=seed, n_jobs=1, verbosity=-1,
            deterministic=True, force_col_wise=True, subsample_freq=1,
        )
        space = {
            "model__n_estimators": Integer(120, 700),
            "model__learning_rate": Real(0.01, 0.18, prior="log-uniform"),
            "model__num_leaves": Integer(7, 63),
            "model__max_depth": Integer(3, 12),
            "model__min_child_samples": Integer(5, 35),
            "model__subsample": Real(0.60, 1.0),
            "model__colsample_bytree": Real(0.60, 1.0),
            "model__reg_alpha": Real(1e-6, 10.0, prior="log-uniform"),
            "model__reg_lambda": Real(0.05, 25.0, prior="log-uniform"),
        }
    else:
        raise KeyError(name)
    return model, space


def bayesian_search(name, seed, X, y, cv, groups, n_iter):
    model, space = model_and_space(name, seed)
    search = BayesSearchCV(
        estimator=Pipeline([("preprocess", preprocessor()), ("model", model)]),
        search_spaces=space,
        n_iter=n_iter,
        # Evaluate four Bayesian-proposed configurations per optimizer update.
        # The total budget remains 100 configurations (20 random + 80 guided).
        n_points=4,
        scoring="r2",
        cv=cv,
        # Each Bayesian step evaluates one candidate across CV folds in parallel.
        n_jobs=10,
        refit=True,
        random_state=seed,
        return_train_score=False,
        error_score="raise",
        optimizer_kwargs={
            "base_estimator": "RF",
            "n_initial_points": min(20, n_iter),
            "acq_func": "EI",
        },
    )
    fit_kwargs = {} if groups is None else {"groups": groups}
    search.fit(X, y, **fit_kwargs)
    return search


def metrics(y_true, y_pred):
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE_mg_g": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE_mg_g": float(mean_absolute_error(y_true, y_pred)),
    }


def params_text(params):
    clean = {k.replace("model__", ""): v for k, v in params.items()}
    return json.dumps(clean, sort_keys=True, default=lambda x: x.item() if hasattr(x, "item") else x)


def append_csv(row: dict, path: Path):
    frame = pd.DataFrame([row])
    frame.to_csv(path, mode="a", header=not path.exists(), index=False, encoding="utf-8-sig")


def completed_keys(path: Path, key_cols):
    if not path.exists():
        return set()
    old = pd.read_csv(path, encoding="utf-8-sig")
    return {tuple(row[c] for c in key_cols) for _, row in old.iterrows()}


def save_predictions(path: Path, protocol_key: str, split_no: int, model: str,
                     df: pd.DataFrame, indices, observed, predicted):
    rows = []
    for pos, idx in enumerate(indices):
        rows.append({
            protocol_key: split_no,
            "Model": model,
            "ID": int(df.iloc[idx]["ID"]),
            "System_ID": df.iloc[idx]["System_ID"],
            "Observed_qe": float(observed.iloc[pos] if hasattr(observed, "iloc") else observed[pos]),
            "Predicted_qe": float(predicted[pos]),
        })
    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False, encoding="utf-8-sig")


def save_outer_assignments(path: Path, protocol_key: str, split_no: int,
                           df: pd.DataFrame, train_indices, test_indices) -> None:
    """Persist the exact outer train/test membership for independent auditing."""
    if path.exists():
        old = pd.read_csv(path, encoding="utf-8-sig")
        if split_no in set(old[protocol_key].astype(int)):
            return
    rows = []
    for subset, indices in (("Training", train_indices), ("Held_out", test_indices)):
        for index in indices:
            rows.append({
                protocol_key: split_no,
                "Subset": subset,
                "ID": int(df.iloc[index]["ID"]),
                "System_ID": df.iloc[index]["System_ID"],
            })
    pd.DataFrame(rows).to_csv(
        path, mode="a", header=not path.exists(), index=False, encoding="utf-8-sig"
    )


def run_record_random(df, n_iter):
    raw_path = OUTDIR / "record_random_raw.csv"
    pred_path = OUTDIR / "record_random_predictions.csv"
    done = completed_keys(raw_path, ["Repetition", "Model"])
    X, y = df[FEATURES], df[TARGET]
    for repetition in range(1, 11):
        seed = BASE_SEED + 10000 + repetition
        train_idx, test_idx = train_test_split(
            np.arange(len(df)), test_size=0.20, shuffle=True, random_state=seed
        )
        save_outer_assignments(
            OUTDIR / "record_random_split_assignments.csv", "Repetition",
            repetition, df, train_idx, test_idx,
        )
        cv = KFold(n_splits=5, shuffle=True, random_state=seed + 1000)
        for name in MODELS:
            if (repetition, name) in done:
                continue
            started = time.time()
            search = bayesian_search(name, seed, X.iloc[train_idx], y.iloc[train_idx], cv, None, n_iter)
            pred = search.predict(X.iloc[test_idx])
            row = {
                "Repetition": repetition, "Seed": seed, "Model": name,
                "Train_n": len(train_idx), "Test_n": len(test_idx),
                "Tuning": f"{n_iter} Bayesian evaluations; 5-fold KFold on training only",
                "Best_inner_CV_R2": float(search.best_score_),
                "Best_params": params_text(search.best_params_),
                "Seconds": round(time.time() - started, 3),
                **metrics(y.iloc[test_idx], pred),
            }
            append_csv(row, raw_path)
            save_predictions(pred_path, "Repetition", repetition, name, df, test_idx, y.iloc[test_idx].reset_index(drop=True), pred)
            print(f"record {repetition:02d} {name:8s} R2={row['R2']:.3f} RMSE={row['RMSE_mg_g']:.2f} ({row['Seconds']:.1f}s)", flush=True)


def run_system_grouped(df, n_iter):
    raw_path = OUTDIR / "system_grouped_raw.csv"
    pred_path = OUTDIR / "system_grouped_predictions.csv"
    done = completed_keys(raw_path, ["Repetition", "Model"])
    X, y, groups = df[FEATURES], df[TARGET], df["System_ID"]
    splitter = GroupShuffleSplit(n_splits=10, test_size=0.20, random_state=BASE_SEED)
    for repetition, (train_idx, test_idx) in enumerate(splitter.split(X, y, groups), 1):
        train_groups, test_groups = groups.iloc[train_idx], groups.iloc[test_idx]
        if set(train_groups) & set(test_groups):
            raise RuntimeError("System_ID leakage detected")
        save_outer_assignments(
            OUTDIR / "system_grouped_split_assignments.csv", "Repetition",
            repetition, df, train_idx, test_idx,
        )
        cv = GroupKFold(n_splits=5, shuffle=True, random_state=BASE_SEED + repetition)
        for name in MODELS:
            if (repetition, name) in done:
                continue
            started = time.time()
            search = bayesian_search(name, BASE_SEED + repetition, X.iloc[train_idx], y.iloc[train_idx], cv, train_groups, n_iter)
            pred = search.predict(X.iloc[test_idx])
            row = {
                "Repetition": repetition, "Seed": BASE_SEED + repetition, "Model": name,
                "Train_n": len(train_idx), "Test_n": len(test_idx),
                "Train_systems": int(train_groups.nunique()), "Test_systems": int(test_groups.nunique()),
                "System_overlap": 0,
                "Tuning": f"{n_iter} Bayesian evaluations; 5-fold GroupKFold by System_ID on training only",
                "Best_inner_CV_R2": float(search.best_score_),
                "Best_params": params_text(search.best_params_),
                "Seconds": round(time.time() - started, 3),
                **metrics(y.iloc[test_idx], pred),
            }
            append_csv(row, raw_path)
            save_predictions(pred_path, "Repetition", repetition, name, df, test_idx, y.iloc[test_idx].reset_index(drop=True), pred)
            print(f"system {repetition:02d} {name:8s} R2={row['R2']:.3f} RMSE={row['RMSE_mg_g']:.2f} ({row['Seconds']:.1f}s)", flush=True)


def summarize_file(raw_name, summary_name):
    raw = pd.read_csv(OUTDIR / raw_name, encoding="utf-8-sig")
    summary = raw.groupby("Model", sort=False).agg(
        Evaluations=("R2", "size"),
        R2_mean=("R2", "mean"), R2_SD=("R2", "std"),
        RMSE_mean_mg_g=("RMSE_mg_g", "mean"), RMSE_SD_mg_g=("RMSE_mg_g", "std"),
        MAE_mean_mg_g=("MAE_mg_g", "mean"), MAE_SD_mg_g=("MAE_mg_g", "std"),
        Training_only_CV_R2_mean=("Best_inner_CV_R2", "mean"),
        Training_only_CV_R2_SD=("Best_inner_CV_R2", "std"),
    ).reset_index()
    summary.to_csv(OUTDIR / summary_name, index=False, encoding="utf-8-sig")
    return summary


def pooled_oof(pred_name, out_name):
    pred = pd.read_csv(OUTDIR / pred_name, encoding="utf-8-sig")
    rows = []
    for name, block in pred.groupby("Model", sort=False):
        rows.append({"Model": name, "OOF_n": len(block), **metrics(block["Observed_qe"], block["Predicted_qe"])})
    pd.DataFrame(rows).to_csv(OUTDIR / out_name, index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["record", "system", "all"], default="all")
    parser.add_argument("--n-iter", type=int, default=100)
    args = parser.parse_args()
    if args.n_iter < 1:
        raise ValueError("--n-iter must be positive")
    df = load_data()
    manifest = {
        "records": len(df), "systems": int(df["System_ID"].nunique()),
        "features": FEATURES,
        "target": TARGET, "feedstock_in_model": False,
        "exact_predictor_duplicates_remaining": 0,
        "Bayesian_evaluations_per_search": args.n_iter,
        "Bayesian_initial_random_evaluations": min(20, args.n_iter),
        "Bayesian_sequential_evaluations": max(0, args.n_iter - 20),
        "Bayesian_surrogate": "Random forest; expected improvement acquisition",
        "base_seed": BASE_SEED,
        "selection_rule": "Training-only cross-validation; no test or outer fold used",
    }
    (OUTDIR / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.stage in ("record", "all"):
        run_record_random(df, args.n_iter)
        print("\nRECORD-LEVEL SUMMARY\n", summarize_file("record_random_raw.csv", "record_random_summary.csv").round(4).to_string(index=False), flush=True)
    if args.stage in ("system", "all"):
        run_system_grouped(df, args.n_iter)
        print("\nSYSTEM-GROUPED SUMMARY\n", summarize_file("system_grouped_raw.csv", "system_grouped_summary.csv").round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
