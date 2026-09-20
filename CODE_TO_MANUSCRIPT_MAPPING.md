# Code-to-manuscript mapping

| Manuscript component | Source code | Principal machine-readable output |
|---|---|---|
| Final 190-record data validation and atomic-ratio standardization | `src/prepare_dataset.py` | `data/Table_S1.csv`; `outputs/data_audit/` |
| Preprocessing and model definitions | `src/model_validation.py` | `outputs/validation/analysis_manifest.json` |
| Bayesian hyperparameter optimization | `src/model_validation.py` | `outputs/validation/*_raw.csv` |
| Ten repeated record-level 8:2 validation | `src/model_validation.py` | `record_random_raw.csv`; predictions and split assignments |
| System_ID grouped validation | `src/model_validation.py` | `system_grouped_raw.csv`; predictions and assignments |
| Figure 1 | `src/record_level_analysis.py` | Spearman correlation CSV |
| Figure 2 | `src/record_level_analysis.py` | OOF and held-out prediction CSVs |
| Figure 3 | `src/record_level_analysis.py` | repeated held-out predictions |
| Record-level conformal calculations | `src/record_level_analysis.py` | conformal repetition, parameter and interval-bound CSVs |
| Final XGBoost selection | `src/final_xai_conformal.py` | model-selection audit and final-model definition CSVs |
| Figure 4 | `src/final_xai_conformal.py` | coverage/width summary, representative-split audit and interval bounds |
| Figure 5 and TreeSHAP values | `src/final_xai_conformal.py` | 190×16 TreeSHAP CSV and importance summaries |
| Figure 6 and key PDPs | `src/final_xai_conformal.py` | key-PDP value CSV |
| System_ID-disjoint conformal sensitivity | `src/grouped_conformal_sensitivity.py` | grouped conformal assignments, bounds and summaries |
| SHAP stability | `src/shap_stability.py` | raw importance/rank values and stability summaries |
| Figures S1–S3 and S5 | `src/supplementary_figures.py` | PNG/PDF figures and complete PDP value CSV |
| Figure S4 | `src/shap_stability.py` | SHAP-stability PNG/PDF and Table S6 CSV |
| Main and supplementary tables | `src/export_tables.py` | machine-readable CSV tables matching the manuscript and Supporting Information |
| Complete execution | `run_full_analysis.py` | all items under `outputs/` |

The manuscript method name corresponding to the implemented uncertainty method
is **uncertainty-scaled split conformal prediction**.  The implementation is not
fully cross-fitted adaptive conformal prediction.  The five auxiliary models
estimate disagreement only; no calibration observation is used to fit them.
