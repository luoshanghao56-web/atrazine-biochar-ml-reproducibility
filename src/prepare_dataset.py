"""Validate the released Table S1 and prepare its numerical model matrix.

The public data folder contains the 190-row, 20-column modeling
table with reviewer-requested Source labels. The author-supplied display
values are retained separately in data/Table_S1_display.csv. Display
labels and units are converted to short internal names in memory; the CSV is
never overwritten. Atomic ratios are recalculated from C, H, O and N.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Table_S1.csv"
AUDIT = ROOT / "outputs" / "data_audit"
AUDIT.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "Temp", "t_res", "SSA", "TPV", "APD", "C", "H", "O", "N",
    "H/C", "O/C", "(O+N)/C", "C0", "Dose", "PH", "t",
]
TARGET = "qe (mg/g)"

PUBLIC_TO_INTERNAL = {
    "System ID": "System_ID",
    "Temp (°C)": "Temp",
    "t_res (h)": "t_res",
    "SSA (m² g⁻¹)": "SSA",
    "TPV (cm³ g⁻¹)": "TPV",
    "APD (nm)": "APD",
    "C (%)": "C",
    "H (%)": "H",
    "O (%)": "O",
    "N (%)": "N",
    "C₀ (mg L⁻¹)": "C0",
    "Dose (mg)": "Dose",
    "pH": "PH",
    "t (h)": "t",
    "qₑ (mg g⁻¹)": TARGET,
}

PUBLIC_COLUMNS = [
    "ID", "Source", "System ID", "Temp (°C)", "t_res (h)", "SSA (m² g⁻¹)",
    "TPV (cm³ g⁻¹)", "APD (nm)", "C (%)", "H (%)", "O (%)", "N (%)",
    "H/C", "O/C", "(O+N)/C", "C₀ (mg L⁻¹)", "Dose (mg)", "pH",
    "t (h)", "qₑ (mg g⁻¹)",
]


def load_released_dataset() -> pd.DataFrame:
    frame = pd.read_csv(DATA, encoding="utf-8-sig")
    if frame.columns.tolist() != PUBLIC_COLUMNS:
        raise ValueError(
            "Archived Table_S1.csv columns or order differ from the repository schema"
        )
    frame = frame.rename(columns=PUBLIC_TO_INTERNAL)
    required = ["ID", "Source", "System_ID", *FEATURES, TARGET]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if frame["Source"].isna().any() or frame["Source"].nunique() != 30:
        raise ValueError("Expected 30 nonmissing source-label groups")
    for column in FEATURES + [TARGET]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    return frame


def standardize_atomic_ratios(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    revised = frame.copy()
    if (revised["C"] <= 0).any():
        bad = revised.loc[revised["C"] <= 0, "ID"].tolist()
        raise ValueError(f"Atomic ratios are undefined for non-positive C: {bad}")

    reported = revised[["ID", "H/C", "O/C", "(O+N)/C"]].copy()
    reported = reported.rename(columns={
        "H/C": "Released_H/C",
        "O/C": "Released_O/C",
        "(O+N)/C": "Released_(O+N)/C",
    })
    calculated = pd.DataFrame({
        "ID": revised["ID"],
        "H/C": (12.0 * revised["H"] / revised["C"]).round(6),
        "O/C": ((12.0 / 16.0) * revised["O"] / revised["C"]).round(6),
        "(O+N)/C": (
            (12.0 / 16.0) * revised["O"] / revised["C"]
            + (12.0 / 14.0) * revised["N"] / revised["C"]
        ).round(6),
    })
    audit = reported.merge(calculated, on="ID", validate="one_to_one")
    for ratio in ("H/C", "O/C", "(O+N)/C"):
        audit[f"Absolute_difference_{ratio}"] = (
            audit[ratio] - audit[f"Released_{ratio}"]
        ).abs()
        revised[ratio] = calculated[ratio].to_numpy()
    return revised, audit


def main() -> None:
    frame = load_released_dataset()
    standardized, ratio_audit = standardize_atomic_ratios(frame)

    if len(standardized) != 190:
        raise RuntimeError(f"Expected 190 model-development records; obtained {len(standardized)}")
    if standardized["System_ID"].nunique() != 149:
        raise RuntimeError(
            f"Expected 149 experimental systems; obtained {standardized['System_ID'].nunique()}"
        )
    if standardized[FEATURES + [TARGET]].isna().any().any():
        raise RuntimeError("Missing predictor or target values remain in the released dataset")
    if standardized[FEATURES].duplicated().any():
        raise RuntimeError("Exact 16-predictor duplicates remain in the released dataset")
    if not np.allclose(
        standardized[["H/C", "O/C", "(O+N)/C"]].to_numpy(float),
        ratio_audit[["H/C", "O/C", "(O+N)/C"]].to_numpy(float),
        atol=5e-7,
        rtol=0,
    ):
        raise RuntimeError("Atomic-ratio standardization failed")

    ratio_audit.to_csv(
        AUDIT / "Atomic_Ratio_Audit_190.csv", index=False, encoding="utf-8-sig"
    )
    validation = pd.DataFrame([
        {"Check": "Model-development records", "Observed": len(standardized), "Expected": 190, "Passed": True},
        {"Check": "Sequential observation IDs", "Observed": int(standardized["ID"].tolist() == list(range(1, 191))), "Expected": 1, "Passed": standardized["ID"].tolist() == list(range(1, 191))},
        {"Check": "Experimental systems", "Observed": standardized["System_ID"].nunique(), "Expected": 149, "Passed": True},
        {"Check": "Numerical predictors", "Observed": len(FEATURES), "Expected": 16, "Passed": True},
        {"Check": "Missing predictor/target values", "Observed": 0, "Expected": 0, "Passed": True},
        {"Check": "Exact predictor duplicates", "Observed": 0, "Expected": 0, "Passed": True},
    ])
    validation.to_csv(
        AUDIT / "Dataset_Validation_190.csv", index=False, encoding="utf-8-sig"
    )

    manifest = {
        "model_development_records": int(len(standardized)),
        "systems": int(standardized["System_ID"].nunique()),
        "numerical_predictors": FEATURES,
        "feedstock_in_model": False,
        "categorical_encoding": "none",
        "missing_predictor_values": 0,
        "exact_predictor_duplicates": 0,
        "atomic_ratio_definitions": {
            "H/C": "12*H_mass_percent/C_mass_percent",
            "O/C": "(12/16)*O_mass_percent/C_mass_percent",
            "(O+N)/C": "(12/16)*O_mass_percent/C_mass_percent + (12/14)*N_mass_percent/C_mass_percent",
        },
    }
    (AUDIT / "Dataset_Manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

