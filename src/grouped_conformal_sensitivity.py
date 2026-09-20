"""System_ID-disjoint sensitivity analysis for split conformal prediction.

The model-fitting, calibration and test subsets contain mutually exclusive
experimental systems.  Standard split conformal prediction is compared with
the same uncertainty-scaled score used in the main record-level analysis.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline

import model_validation as core


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "grouped_conformal"
OUT.mkdir(parents=True, exist_ok=True)


def pipeline_from_clean_params(params: dict, seed: int) -> Pipeline:
    model, _ = core.model_and_space("XGBoost", seed)
    pipe = Pipeline([("preprocess", core.preprocessor()), ("model", model)])
    pipe.set_params(**{f"model__{key}": value for key, value in params.items()})
    return pipe


def three_way_group_split(frame: pd.DataFrame, repetition: int):
    groups = frame["System_ID"]
    outer = GroupShuffleSplit(
        n_splits=10, test_size=.20, random_state=core.BASE_SEED + 31000
    )
    pool_idx, test_idx = list(outer.split(frame, groups=groups))[repetition - 1]
    pool_groups = groups.iloc[pool_idx]
    calibration_split = GroupShuffleSplit(
        n_splits=1, test_size=.25,
        random_state=core.BASE_SEED + 32000 + repetition,
    )
    fit_relative, calibration_relative = next(
        calibration_split.split(frame.iloc[pool_idx], groups=pool_groups)
    )
    fit_idx = pool_idx[fit_relative]
    calibration_idx = pool_idx[calibration_relative]
    group_sets = [set(groups.iloc[index]) for index in (fit_idx, calibration_idx, test_idx)]
    if group_sets[0] & group_sets[1] or group_sets[0] & group_sets[2] or group_sets[1] & group_sets[2]:
        raise RuntimeError("System_ID leakage among fitting, calibration and test subsets")
    return fit_idx, calibration_idx, test_idx


def auxiliary_disagreement(frame, fit_idx, calibration_idx, test_idx, params, seed):
    X, y = frame[core.FEATURES], frame[core.TARGET]
    groups = frame["System_ID"].iloc[fit_idx]
    cv = GroupKFold(n_splits=5, shuffle=True, random_state=seed + 2000)
    calibration_predictions, test_predictions = [], []
    for fold, (train_relative, _) in enumerate(
        cv.split(X.iloc[fit_idx], y.iloc[fit_idx], groups), 1
    ):
        pipe = pipeline_from_clean_params(params, seed + fold)
        pipe.fit(X.iloc[fit_idx[train_relative]], y.iloc[fit_idx[train_relative]])
        calibration_predictions.append(pipe.predict(X.iloc[calibration_idx]))
        test_predictions.append(pipe.predict(X.iloc[test_idx]))
    return (
        np.std(calibration_predictions, axis=0, ddof=1),
        np.std(test_predictions, axis=0, ddof=1),
    )


def finite_sample_quantile(scores, alpha):
    ordered = np.sort(np.asarray(scores, float))
    rank = min(len(ordered), max(1, int(math.ceil((len(ordered) + 1) * (1 - alpha)))))
    return float(ordered[rank - 1]), rank


def qe_range(value: float) -> str:
    if value < 10:
        return "Low (<10)"
    if value < 50:
        return "Medium (10–<50)"
    return "High (≥50)"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-iter", type=int, default=100)
    args = parser.parse_args()
    frame = core.load_data()
    X, y = frame[core.FEATURES], frame[core.TARGET]
    result_rows, interval_rows, parameter_rows, assignment_rows = [], [], [], []

    for repetition in range(1, 11):
        fit_idx, calibration_idx, test_idx = three_way_group_split(frame, repetition)
        seed = core.BASE_SEED + 33000 + repetition
        inner = GroupKFold(n_splits=5, shuffle=True, random_state=seed + 1000)
        search = core.bayesian_search(
            "XGBoost", seed, X.iloc[fit_idx], y.iloc[fit_idx], inner,
            frame["System_ID"].iloc[fit_idx], args.n_iter,
        )
        model = search.best_estimator_
        clean_params = {
            key.replace("model__", ""): value for key, value in search.best_params_.items()
        }
        calibration_prediction = model.predict(X.iloc[calibration_idx])
        test_prediction = model.predict(X.iloc[test_idx])
        sigma_calibration, sigma_test = auxiliary_disagreement(
            frame, fit_idx, calibration_idx, test_idx, clean_params, seed
        )
        median_sigma = max(float(np.median(sigma_calibration)), 1e-12)

        for subset, indices in (
            ("Proper_training", fit_idx), ("Calibration", calibration_idx), ("Test", test_idx)
        ):
            for index in indices:
                assignment_rows.append({
                    "Repetition": repetition,
                    "Subset": subset,
                    "ID": int(frame.iloc[index]["ID"]),
                    "System_ID": frame.iloc[index]["System_ID"],
                })

        for method, beta in (
            ("Standard split conformal", 0.0),
            ("Uncertainty-scaled split conformal", 1.0),
        ):
            scale_calibration = 1 + beta * sigma_calibration / median_sigma
            scale_test = 1 + beta * sigma_test / median_sigma
            scores = np.abs(y.iloc[calibration_idx].to_numpy() - calibration_prediction) / scale_calibration
            for alpha in (.10, .05):
                quantile, rank = finite_sample_quantile(scores, alpha)
                lower = np.maximum(0, test_prediction - quantile * scale_test)
                upper = test_prediction + quantile * scale_test
                observed = y.iloc[test_idx].to_numpy()
                covered = (observed >= lower) & (observed <= upper)
                result_rows.append({
                    "Repetition": repetition,
                    "Method": method,
                    "Alpha": alpha,
                    "Nominal_coverage": 1 - alpha,
                    "Proper_training_n": len(fit_idx),
                    "Calibration_n": len(calibration_idx),
                    "Test_n": len(test_idx),
                    "Proper_training_systems": frame["System_ID"].iloc[fit_idx].nunique(),
                    "Calibration_systems": frame["System_ID"].iloc[calibration_idx].nunique(),
                    "Test_systems": frame["System_ID"].iloc[test_idx].nunique(),
                    "Empirical_coverage": float(covered.mean()),
                    "Mean_width_mg_g": float(np.mean(upper - lower)),
                    "Median_width_mg_g": float(np.median(upper - lower)),
                    "Finite_sample_quantile": quantile,
                    "Finite_sample_rank": rank,
                    "Point_R2": core.metrics(observed, test_prediction)["R2"],
                })
                for position, index in enumerate(test_idx):
                    interval_rows.append({
                        "Repetition": repetition,
                        "Method": method,
                        "Alpha": alpha,
                        "ID": int(frame.iloc[index]["ID"]),
                        "System_ID": frame.iloc[index]["System_ID"],
                        "qe_range": qe_range(float(observed[position])),
                        "Observed_qe": float(observed[position]),
                        "Predicted_qe": float(test_prediction[position]),
                        "Lower": float(lower[position]),
                        "Upper": float(upper[position]),
                        "Covered": bool(covered[position]),
                        "Width_mg_g": float(upper[position] - lower[position]),
                    })
        parameter_rows.append({
            "Repetition": repetition,
            "Seed": seed,
            "Best_inner_CV_R2": float(search.best_score_),
            "Best_params": json.dumps(clean_params, sort_keys=True),
        })
        print(f"Grouped conformal repetition {repetition}/10 completed", flush=True)

    results = pd.DataFrame(result_rows)
    intervals = pd.DataFrame(interval_rows)
    results.to_csv(OUT / "Grouped_Conformal_Repetitions.csv", index=False, encoding="utf-8-sig")
    intervals.to_csv(OUT / "Grouped_Conformal_Interval_Bounds.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(parameter_rows).to_csv(
        OUT / "Grouped_Conformal_Best_Parameters.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(assignment_rows).to_csv(
        OUT / "Grouped_Conformal_Split_Assignments.csv", index=False, encoding="utf-8-sig"
    )
    summary = results.groupby(["Method", "Alpha"], sort=False).agg(
        Evaluations=("Empirical_coverage", "size"),
        Coverage_mean=("Empirical_coverage", "mean"),
        Coverage_SD=("Empirical_coverage", "std"),
        Mean_width_mean_mg_g=("Mean_width_mg_g", "mean"),
        Mean_width_SD_mg_g=("Mean_width_mg_g", "std"),
        Median_width_mean_mg_g=("Median_width_mg_g", "mean"),
        Point_R2_mean=("Point_R2", "mean"),
        Point_R2_SD=("Point_R2", "std"),
    ).reset_index()
    summary.to_csv(OUT / "Grouped_Conformal_Summary.csv", index=False, encoding="utf-8-sig")
    range_summary = intervals.groupby(["Method", "Alpha", "qe_range"], sort=False).agg(
        n=("Covered", "size"), Coverage=("Covered", "mean"),
        Mean_width_mg_g=("Width_mg_g", "mean"),
    ).reset_index()
    range_summary.to_csv(
        OUT / "Grouped_Conformal_qe_Range_Summary.csv", index=False, encoding="utf-8-sig"
    )


if __name__ == "__main__":
    main()
