"""Reproduce Supporting Information Table S8 from the released CSV files.

The two training arms contain the original 212 measurements or the 190
aggregated profiles. Each arm predicts the same original measurements from
held-out source groups. The XGBoost configuration is selected by inner
source-grouped CV on the 190-profile outer training subset only.

Run from the repository root:
    python src/aggregation_sensitivity.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import source_grouped_validation as grouped


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "original_212.csv"
CROSSWALK = ROOT / "data" / "aggregation_crosswalk_190.csv"
OUT = ROOT / "outputs" / "aggregation_sensitivity"
TARGET = grouped.TARGET
FEATURES = grouped.FEATURES


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    profiles = grouped.load_data()
    raw = pd.read_csv(RAW, encoding="utf-8-sig")
    crosswalk = pd.read_csv(CROSSWALK, encoding="utf-8-sig")

    if len(raw) != 212 or raw.Original_ID.nunique() != 212:
        raise ValueError("Expected 212 uniquely identified original measurements")
    if len(crosswalk) != 190 or crosswalk.ID.nunique() != 190:
        raise ValueError("Expected a one-to-one crosswalk for 190 profiles")
    if raw.Mapped_ID.isna().any() or not set(raw.Mapped_ID).issubset(set(profiles.ID)):
        raise ValueError("Every original measurement must map to a released profile")
    if raw[FEATURES + [TARGET, "Publication_ID"]].isna().any().any():
        raise ValueError("Original measurement or source value is missing")

    linked = raw.merge(
        profiles[["ID", "System_ID", "Source", TARGET]],
        left_on="Mapped_ID", right_on="ID", how="left", validate="many_to_one",
        suffixes=("", "_profile"),
    )
    if not linked.Publication_ID.eq(linked.Source).all():
        raise ValueError("Original and profile source labels differ")
    if not linked.groupby("Mapped_ID").Original_ID.nunique().eq(
        linked.groupby("Mapped_ID").size()
    ).all():
        raise ValueError("An original measurement was mapped twice")

    for row in crosswalk.itertuples(index=False):
        members = sorted(int(value) for value in str(row.Original_IDs).split(";"))
        actual = sorted(raw.loc[raw.Mapped_ID.eq(row.ID), "Original_ID"].astype(int))
        if members != actual or len(actual) != int(row.Raw_n):
            raise ValueError(f"Crosswalk membership mismatch for profile {row.ID}")
        observed = raw.loc[raw.Mapped_ID.eq(row.ID), TARGET].mean()
        target = profiles.loc[profiles.ID.eq(row.ID), TARGET].iloc[0]
        if not np.isclose(observed, target, rtol=0, atol=1e-9):
            raise ValueError(f"Response average mismatch for profile {row.ID}")
        if not np.isclose(observed, row.Revised_qe, rtol=0, atol=1e-9):
            raise ValueError(f"Crosswalk response mismatch for profile {row.ID}")

    repeated = crosswalk.loc[crosswalk.Raw_n.gt(1), "Raw_n"]
    if len(repeated) != 10 or repeated.sum() != 32 or repeated.sum() - len(repeated) != 22:
        raise ValueError("Expected 32 measurements in ten repeated profiles")
    return profiles, raw


def run(repetitions: int = 2) -> None:
    if not 1 <= repetitions <= 10:
        raise ValueError("repetitions must be between 1 and 10")
    profiles, raw = load_inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    predictions: list[dict] = []
    fits: list[dict] = []

    for repetition in range(1, repetitions + 1):
        outer = GroupKFold(
            n_splits=5, shuffle=True,
            random_state=grouped.BASE_SEED + 7100 + repetition,
        )
        for fold, (train_index, test_index) in enumerate(
            outer.split(profiles, groups=profiles.Source), 1
        ):
            train_profiles = profiles.iloc[train_index]
            test_sources = set(profiles.iloc[test_index].Source)
            train_sources = set(train_profiles.Source)
            if train_sources & test_sources:
                raise AssertionError("Source overlap between training and testing")
            train_raw = raw.loc[raw.Publication_ID.isin(train_sources)]
            held_out = raw.loc[raw.Publication_ID.isin(test_sources)]
            seed = grouped.BASE_SEED + 8000 + 100 * repetition + fold
            inner_rmse, _, params = grouped.inner_selection(
                train_profiles, seed, ["XGBoost"]
            )[0]

            for label, training in (
                ("Original 212", train_raw),
                ("Revised 190", train_profiles),
            ):
                model = grouped.estimator("XGBoost", params, seed)
                model.fit(training[FEATURES], training[TARGET])
                predicted = model.predict(held_out[FEATURES])
                fits.append(dict(
                    Repeat=repetition, Fold=fold, Training_pool=label,
                    Train_n=len(training), Test_n=len(held_out),
                    Train_sources=len(train_sources), Test_sources=len(test_sources),
                    Shared_sources=0, Inner_RMSE=inner_rmse,
                    Parameters=json.dumps(params, sort_keys=True),
                ))
                for original_id, source, observed, estimate in zip(
                    held_out.Original_ID,
                    held_out.Publication_ID,
                    held_out[TARGET],
                    predicted,
                ):
                    predictions.append(dict(
                        Repeat=repetition, Fold=fold, Training_pool=label,
                        Original_ID=int(original_id), Source=source,
                        Observed=float(observed),
                        Predicted=float(estimate),
                    ))
        print(f"Complete repetition {repetition}/{repetitions}", flush=True)

    pred = pd.DataFrame(predictions)
    audit = pd.DataFrame(fits)
    counts = pred.groupby(["Training_pool", "Repeat"]).Original_ID.agg(
        ["size", "nunique"]
    )
    if not counts.eq(212).all().all() or audit.Shared_sources.ne(0).any():
        raise AssertionError("Incomplete or overlapping held-out predictions")

    rows = []
    for (label, repetition), frame in pred.groupby(
        ["Training_pool", "Repeat"], sort=False
    ):
        rows.append(dict(
            Training_pool=label, Repeat=repetition,
            **grouped.metrics(frame.Observed, frame.Predicted), n=len(frame),
        ))
    summary = pd.DataFrame(rows).sort_values(["Training_pool", "Repeat"])
    pred.to_csv(OUT / "predictions.csv", index=False)
    audit.to_csv(OUT / "fit_audit.csv", index=False)
    summary.to_csv(OUT / "by_repeat.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=2)
    arguments = parser.parse_args()
    run(arguments.repetitions)
