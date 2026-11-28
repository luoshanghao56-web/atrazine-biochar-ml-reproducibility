"""Ten repeated, source-disjoint five-fold evaluations for the 190-row Table S1.

Run from the repository root: python src/source_grouped_validation.py
Outputs are written to outputs/source_grouped_validation/. Each source is held
out once per repetition. Per-repetition metrics pool all 190 out-of-fold
predictions; the reported SD is across the ten complete repetitions.
"""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

import prepare_dataset

ROOT = Path(__file__).resolve().parents[1]
FEATURES = prepare_dataset.FEATURES
TARGET = prepare_dataset.TARGET
BASE_SEED = 20260912
GRIDS = {
    "RF": dict(n_estimators=[125], max_depth=[5, 10, None], min_samples_leaf=[1, 3]),
    "XGBoost": dict(n_estimators=[220], max_depth=[2, 3, 5], min_child_weight=[1, 4], learning_rate=[0.055]),
    "GBR": dict(n_estimators=[180], max_depth=[2, 3, 5], min_samples_leaf=[1, 4]),
    "LightGBM": dict(n_estimators=[180], num_leaves=[7, 15, 23], min_child_samples=[7, 17]),
}


def load_data() -> pd.DataFrame:
    released = prepare_dataset.load_released_dataset()
    df, _ = prepare_dataset.standardize_atomic_ratios(released)
    # The source-grouped reanalysis used full-precision reconstructed ratios.
    df["H/C"] = 12.0 * df["H"] / df["C"]
    df["O/C"] = (12.0 / 16.0) * df["O"] / df["C"]
    df["(O+N)/C"] = df["O/C"] + (12.0 / 14.0) * df["N"] / df["C"]
    crosswalk = pd.read_csv(ROOT / "data" / "source_crosswalk_190.csv", dtype={"Source": str})
    if crosswalk.columns.tolist() != ["ID", "SI_ID", "System_ID", "Source"]:
        raise ValueError("Source crosswalk has unexpected columns")
    if crosswalk.ID.duplicated().any() or crosswalk.SI_ID.duplicated().any():
        raise ValueError("Source crosswalk has duplicate IDs")
    merged = df.merge(crosswalk, on="ID", how="left", validate="one_to_one",
                      suffixes=("", "_crosswalk"))
    if len(merged) != 190 or merged.Source_crosswalk.isna().any():
        raise ValueError("Source crosswalk must map all 190 records")
    if not merged.System_ID.eq(merged.System_ID_crosswalk).all():
        raise ValueError("System IDs differ between model data and crosswalk")
    if not merged.Source.eq(merged.Source_crosswalk).all():
        raise ValueError("Source labels differ between model data and crosswalk")
    if merged.Source.nunique() != 30:
        raise ValueError("Expected 30 source-label groups")
    return merged.sort_values("ID").reset_index(drop=True)


def configurations(name: str):
    grid = GRIDS[name]
    return [dict(zip(grid, values)) for values in product(*grid.values())]


def estimator(name: str, params: dict, seed: int):
    if name == "RF":
        model = RandomForestRegressor(random_state=seed, n_jobs=1, max_features=0.75, **params)
    elif name == "XGBoost":
        model = XGBRegressor(random_state=seed, n_jobs=1, objective="reg:squarederror",
                             tree_method="hist", subsample=0.85, colsample_bytree=0.85,
                             verbosity=0, **params)
    elif name == "GBR":
        model = GradientBoostingRegressor(random_state=seed, learning_rate=0.055,
                                          subsample=0.85, **params)
    elif name == "LightGBM":
        model = LGBMRegressor(random_state=seed, n_jobs=1, verbosity=-1,
                             deterministic=True, force_col_wise=True,
                             learning_rate=0.055, **params)
    else:
        raise ValueError(name)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def metrics(observed, predicted):
    return dict(R2=float(r2_score(observed, predicted, force_finite=False)),
                RMSE=float(np.sqrt(mean_squared_error(observed, predicted))),
                MAE=float(mean_absolute_error(observed, predicted)))


def inner_selection(train: pd.DataFrame, seed: int, families: list[str]):
    splitter = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(splitter.split(train, groups=train.Source))
    ranked = []
    for name in families:
        for params in configurations(name):
            observed, predicted = [], []
            for fit_idx, valid_idx in folds:
                fit, valid = train.iloc[fit_idx], train.iloc[valid_idx]
                model = estimator(name, params, seed)
                model.fit(fit[FEATURES], fit[TARGET])
                observed.extend(valid[TARGET].to_numpy())
                predicted.extend(model.predict(valid[FEATURES]))
            ranked.append((np.sqrt(mean_squared_error(observed, predicted)), name, params))
    ranked.sort(key=lambda row: row[0])
    return ranked


def run(repetitions: int, families: list[str]) -> None:
    data = load_data()
    out = ROOT / "outputs" / "source_grouped_validation"
    out.mkdir(parents=True, exist_ok=True)
    predictions, fits = [], []
    for repetition in range(1, repetitions + 1):
        outer = GroupKFold(n_splits=5, shuffle=True,
                          random_state=BASE_SEED + 7100 + repetition)
        for fold, (train_idx, test_idx) in enumerate(outer.split(data, groups=data.Source), 1):
            train, test = data.iloc[train_idx], data.iloc[test_idx]
            overlap = set(train.Source) & set(test.Source)
            if overlap:
                raise AssertionError(f"Source leakage: {overlap}")
            seed = BASE_SEED + 8000 + 100 * repetition + fold
            ranked = inner_selection(train, seed, families)
            selected = {name: next(row for row in ranked if row[1] == name) for name in families}
            cases = [("Nested-selected", ranked[0])] + [(name, selected[name]) for name in families]
            for method, (inner_rmse, family, params) in cases:
                model = estimator(family, params, seed)
                model.fit(train[FEATURES], train[TARGET])
                values = model.predict(test[FEATURES])
                fits.append(dict(Repeat=repetition, Fold=fold, Method=method,
                                 Model=family, Inner_RMSE=inner_rmse,
                                 Parameters=json.dumps(params, sort_keys=True),
                                 Train_n=len(train), Test_n=len(test), Shared_sources=0))
                for record_id, si_id, source, observed, value in zip(
                    test.ID, test.SI_ID, test.Source, test[TARGET], values
                ):
                    predictions.append(dict(Repeat=repetition, Fold=fold, Method=method,
                                            Model=family, ID=int(record_id), SI_ID=int(si_id), Source=source,
                                            Observed=float(observed),
                                            Predicted=float(value)))
        print(f"Complete repetition {repetition}/{repetitions}", flush=True)
    pred = pd.DataFrame(predictions)
    fit = pd.DataFrame(fits)
    if not pred.groupby(["Method", "Repeat"]).ID.nunique().eq(190).all():
        raise AssertionError("Every model must predict each record exactly once per repetition")
    if pred.groupby(["Method", "Repeat"]).size().ne(190).any():
        raise AssertionError("Repeated test records found within a complete repetition")
    summary = pd.DataFrame([dict(Method=method, Repeat=rep,
                                 **metrics(group.Observed, group.Predicted), n=len(group))
                            for (method, rep), group in pred.groupby(["Method", "Repeat"], sort=False)])
    aggregate = summary.groupby("Method").agg(
        R2_mean=("R2", "mean"), R2_sd=("R2", "std"),
        RMSE_mean=("RMSE", "mean"), RMSE_sd=("RMSE", "std"),
        MAE_mean=("MAE", "mean"), MAE_sd=("MAE", "std"))
    pred.to_csv(out / "predictions.csv", index=False)
    fit.to_csv(out / "fit_audit.csv", index=False)
    summary.to_csv(out / "by_repeat.csv", index=False)
    aggregate.to_csv(out / "aggregate.csv")
    print(aggregate.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--families", nargs="+", choices=list(GRIDS), default=list(GRIDS))
    args = parser.parse_args()
    if not 1 <= args.repetitions <= 10:
        parser.error("--repetitions must be between 1 and 10")
    run(args.repetitions, args.families)
