# Atrazine adsorption by biochar: complete reproducibility source code

This repository contains the complete source code and machine-readable data
needed to reproduce the revised computational analyses, main figures, and
supplementary outputs for the atrazine–biochar manuscript.

## What this release resolves

The release replaces the earlier abbreviated reproduction workflow.  It uses
one internally consistent analysis definition for data cleaning, preprocessing,
Bayesian optimization, repeated and grouped validation, model selection,
residual diagnostics, split conformal prediction, TreeSHAP, partial dependence,
and figure/table generation.  No script depends on an author-specific absolute
file path.

## Data

- `data/Table_S1.csv`: the same 190-row, 19-column table presented as Table S1
  in the Supporting Information. It contains sequential IDs 1–190,
  `System_ID`, 16 numerical predictors, and experimental `qₑ`.
- `src/prepare_dataset.py`: standardizes the three atomic ratios and validates
  record count, experimental-system count, missingness and duplicate predictors.
- `outputs/data_audit/`: generated atomic-ratio and data-validation audit files.

The 16 numerical predictors are `Temp`, `t_res`, `SSA`, `TPV`, `APD`, `C`, `H`,
`O`, `N`, `H/C`, `O/C`, `(O+N)/C`, `C0`, `Dose`, `pH`, and `t`. No categorical
predictor or one-hot encoding is used.

## Analysis workflow

1. `prepare_dataset.py`: validation and atomic-ratio standardization of the
   released 190-record model-development dataset.
2. `model_validation.py`: RF, XGBoost, GBR and LightGBM comparison using ten
   repeated record-level 8:2 splits and ten System_ID-disjoint splits.
3. `record_level_analysis.py`: five-fold OOF training predictions, held-out test
   predictions, residual diagnostics, record-level split conformal calculations,
   and Figures 1–3.
4. `final_xai_conformal.py`: training-only final-model selection, Figure 4,
   one-point-per-record TreeSHAP (Figure 5), and original-unit PDPs (Figure 6).
5. `grouped_conformal_sensitivity.py`: repeated System_ID-disjoint comparison of
   standard and uncertainty-scaled split conformal prediction.
6. `shap_stability.py`: TreeSHAP importance and rank stability across ten
   training subsets using a fixed final XGBoost configuration.
7. `supplementary_figures.py`: Figures S1, S2, S3 and S5. Figure S4 is created
   by `shap_stability.py`, giving exactly the five figures in the Supporting
   Information.
8. `export_tables.py`: machine-readable main and supplementary tables.

## Leakage control and model selection

All imputation, scaling, model fitting and hyperparameter optimization occur
inside the corresponding training data.  Test or outer-fold observations are
not used for preprocessing, tuning, split selection, random-seed selection or
model selection.  The final XGBoost model is selected using the mean internal
five-fold CV R2 across the ten record-level training subsets.  Held-out test
performance is used only for evaluation.

The preprocessing pipeline contains a median imputer as a safeguard and a
Z-score scaler.  The frozen 190-record table contains no missing predictor
values, so the imputer does not change the published dataset.

## Conformal prediction

The implemented method is **uncertainty-scaled split conformal prediction**,
not fully cross-fitted or online adaptive conformal prediction.  In each
record-level repetition, 114 records are used for proper training, 38 for
calibration and 38 for testing.  Calibration observations are not used to fit
the center model or any of the five auxiliary models.  The auxiliary models are
used only to estimate disagreement.  A standard split conformal method is
calculated as the beta=0 baseline.  The System_ID-disjoint analysis repeats the
same principle while keeping complete experimental systems in separate subsets.

## Computational environment

- Python 3.12.14
- Base random seed: 20260912
- Exact package versions: `requirements.txt`
- Conda specification: `environment.yml`
- Complete fixed settings: `analysis_configuration.json`

## Reproduce the manuscript analysis

Create and activate a clean environment, then install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the complete publication workflow:

```bash
python run_full_analysis.py --n-iter 100
```

Windows users may run `run_full_analysis.bat`; macOS/Linux users may run
`bash run_full_analysis.sh`.  The full Bayesian workflow is computationally
expensive because each search evaluates 100 configurations.  The scripts save
checkpoint CSV files after completed fits.

For a fast software check only, a smaller value may be supplied, for example
`--n-iter 2`.  Such a run verifies execution but does not reproduce the
publication results.  Because an abbreviated search can change the temporary
ranking of model types, smoke-test mode emits a warning and continues through
the prespecified publication XGBoost branch only to verify that every analysis
and export step executes.  It must not be used to replace the frozen
publication metrics in `results/`.

Run the data and split-integrity tests with:

```bash
python -m unittest discover -s tests -v
```

## Outputs

- `outputs/validation/`: raw metrics, predictions and model parameters for all
  repeated and grouped evaluations.
- `outputs/supporting_data/`: OOF/test predictions, conformal bounds, final
  XGBoost definition, TreeSHAP values and PDP values.
- `outputs/grouped_conformal/`: System_ID-disjoint conformal results and subset
  assignments.
- `outputs/shap_stability/`: feature-level importance/rank stability outputs.
- `outputs/main_figures/`: Figures 1–6 in PNG and PDF formats.
- `outputs/supplementary_figures/`: supplementary figures in PNG and PDF.
- `outputs/tables/`: machine-readable Tables S2–S6 and manuscript tables.

`figures/main/` contains Figures 1–6, and `figures/supplementary/` contains
exactly Figures S1–S5 from the current Supporting Information. `results/`
contains the frozen validation, conformal, prediction, SHAP and PDP outputs.
These files are kept separate from `outputs/`, so a clean execution does not
silently reuse them as checkpoints.

## Interpretation limits

Record-level performance describes interpolation within literature-represented
domains.  Lower performance under System_ID grouping is reported as a
limitation rather than hidden.  SHAP and PDP results describe associations
learned by the model and do not establish causal adsorption mechanisms or
experimentally verified optima.
