"""Generate manuscript and supplementary tables from machine-readable outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import model_validation as core


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
TABLES = OUT / "tables"
TABLES.mkdir(parents=True, exist_ok=True)


def read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def main() -> None:
    data = read(ROOT / "data" / "Table_S1.csv")
    record_summary = read(core.OUTDIR / "record_random_summary.csv")
    system_summary = read(core.OUTDIR / "system_grouped_summary.csv")
    record_raw = read(core.OUTDIR / "record_random_raw.csv")
    conformal = read(OUT / "supporting_data" / "Record_Level_Conformal_Repetitions.csv")
    grouped_conformal = read(OUT / "grouped_conformal" / "Grouped_Conformal_Repetitions.csv")
    shap_summary = read(OUT / "shap_stability" / "Table_S6_SHAP_Stability_Summary.csv")
    definition = read(OUT / "supporting_data" / "Final_XGBoost_Model_Definition.csv")

    parameters = json.loads(definition.loc[0, "Best_params"])
    table1 = pd.DataFrame({"Hyperparameter": list(parameters), "Selected_value": list(parameters.values())})
    table1.to_csv(TABLES / "Main_Table_1_Final_XGBoost_Hyperparameters.csv",
                  index=False, encoding="utf-8-sig")

    table2 = record_summary[[
        "Model", "R2_mean", "R2_SD", "RMSE_mean_mg_g", "RMSE_SD_mg_g",
        "MAE_mean_mg_g", "MAE_SD_mg_g", "Training_only_CV_R2_mean",
        "Training_only_CV_R2_SD",
    ]].copy()
    table2.to_csv(TABLES / "Main_Table_2_Repeated_Test_Performance.csv",
                  index=False, encoding="utf-8-sig")

    table3 = pd.DataFrame({
        "Parameter": ["H/C ratio", "Specific surface area", "Average pore diameter",
                      "Pyrolysis temperature", "Pyrolysis residence time"],
        "Model-derived candidate favourable range": ["<0.4", "300–500 m2/g", "2–10 nm",
                                                       "700–900 °C", "≥4 h"],
        "Interpretation": ["PDP/SHAP association; not a causal optimum"] * 5,
    })
    table3.to_csv(TABLES / "Main_Table_3_Candidate_Favourable_Ranges.csv",
                  index=False, encoding="utf-8-sig")

    table_s2 = pd.DataFrame([
        ("ID", "Unique observation identifier", "-", "Identifier"),
        ("System_ID", "Encoded biochar preparation-system identifier", "-", "Grouped validation / tracing"),
        ("Temp", "Pyrolysis temperature", "°C", "Model input"),
        ("t_res", "Pyrolysis residence time", "h", "Model input"),
        ("SSA", "Specific surface area", "m² g⁻¹", "Model input"),
        ("TPV", "Total pore volume", "cm³ g⁻¹", "Model input"),
        ("APD", "Average pore diameter", "nm", "Model input"),
        ("C, H, O, N", "Elemental contents", "%", "Model inputs"),
        ("H/C", "Atomic hydrogen-to-carbon ratio", "-", "Model input"),
        ("O/C", "Atomic oxygen-to-carbon ratio", "-", "Model input"),
        ("(O+N)/C", "Combined oxygen- and nitrogen-to-carbon atomic ratio", "-", "Model input"),
        ("C₀", "Initial atrazine concentration", "mg L⁻¹", "Model input"),
        ("Dose", "Source-reported biochar mass", "mg", "Model input"),
        ("pH", "Initial solution pH", "-", "Model input"),
        ("t", "Adsorption contact time", "h", "Model input"),
        ("qₑ", "Experimental equilibrium adsorption capacity", "mg g⁻¹", "Prediction target"),
    ], columns=["Field", "Definition", "Unit", "Role"])
    table_s2.to_csv(TABLES / "Table_S2_Field_Definitions.csv", index=False, encoding="utf-8-sig")

    table_s3 = pd.DataFrame([
        ("RF", "Trees, depth, feature fraction, minimum split/leaf size"),
        ("XGBoost", "Trees, learning rate, depth, child weight, row/feature fractions, α/λ, γ"),
        ("GBR", "Trees, learning rate, depth, split/leaf size, subsampling, feature fraction"),
        ("LightGBM", "Trees, learning rate, leaves, depth, child samples, row/feature fractions, α/λ"),
    ], columns=["Model", "Key optimized parameters"])
    table_s3["Budget and objective"] = (
        "20 random + 80 Bayesian updates; mean five-fold training-CV R²"
    )
    table_s3.to_csv(TABLES / "Table_S3_Hyperparameter_Optimization_Protocol.csv",
                    index=False, encoding="utf-8-sig")

    columns = ["Model", "R2_mean", "R2_SD", "RMSE_mean_mg_g", "RMSE_SD_mg_g",
               "MAE_mean_mg_g", "MAE_SD_mg_g"]
    validation_combined = pd.concat([
        record_summary[columns].assign(Validation="Record-level repeated 8:2"),
        system_summary[columns].assign(Validation="System_ID-disjoint repeated 8:2"),
    ], ignore_index=True)
    validation_combined = validation_combined[["Validation", *columns]]
    validation_combined.to_csv(TABLES / "Table_S4_Validation_Performance.csv",
                               index=False, encoding="utf-8-sig")

    def conformal_summary(frame: pd.DataFrame, partition: str) -> pd.DataFrame:
        coverage_column = "Coverage" if "Coverage" in frame.columns else "Empirical_coverage"
        grouped = frame.groupby(["Method", "Alpha"], sort=False).agg(
            Coverage_mean=(coverage_column, "mean"),
            Coverage_SD=(coverage_column, "std"),
            Mean_width_mean_mg_g=("Mean_width_mg_g", "mean"),
            Mean_width_SD_mg_g=("Mean_width_mg_g", "std"),
        ).reset_index()
        grouped.insert(0, "Partition", partition)
        grouped["Nominal"] = ((1 - grouped["Alpha"]) * 100).round().astype(int).astype(str) + "%"
        return grouped

    table_s5_record = conformal_summary(conformal, "Record-level")
    table_s5_system = conformal_summary(grouped_conformal, "System_ID-disjoint")
    table_s5_system = table_s5_system[table_s5_system["Alpha"].eq(.05)]
    table_s5 = pd.concat([table_s5_record, table_s5_system], ignore_index=True)
    table_s5.to_csv(TABLES / "Table_S5_Split_Conformal_Prediction.csv",
                    index=False, encoding="utf-8-sig")

    table_s6 = shap_summary.rename(columns={
        "Mean_abs_SHAP_mean_mg_g": "Mean_abs_SHAP_mean",
        "Mean_abs_SHAP_SD_mg_g": "Mean_abs_SHAP_SD",
        "Final_model_rank": "Final_rank",
    })[["Feature", "Mean_abs_SHAP_mean", "Mean_abs_SHAP_SD", "Rank_mean",
        "Rank_SD", "Top5_frequency", "Final_rank"]]
    table_s6.to_csv(TABLES / "Table_S6_XGBoost_SHAP_Stability.csv",
                    index=False, encoding="utf-8-sig")

    manifest = pd.DataFrame([
        {"Output": "Main Table 1", "Source": "training-only selected XGBoost configuration"},
        {"Output": "Main Table 2", "Source": "10 repeated record-level held-out tests"},
        {"Output": "Main Table 3", "Source": "model-derived SHAP/PDP candidate regions"},
        {"Output": "Supplementary tables", "Source": "data audit and machine-readable analysis outputs"},
    ])
    manifest.to_csv(TABLES / "Table_Generation_Manifest.csv", index=False, encoding="utf-8-sig")
    print(TABLES)


if __name__ == "__main__":
    main()
