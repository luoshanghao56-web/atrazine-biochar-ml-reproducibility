# Atrazine adsorption by biochar computational materials

This repository contains the archived 190-record benchmark workflow, the
ten-repetition source-grouped validation, and the paired 212-versus-190
aggregation sensitivity analysis. Source-disjoint conformal comparison and
grouped SHAP sensitivity require further scripts before every second-round
analysis can be reproduced from one command.

## Scope of this update

The update adds the released ID-to-source crosswalk, ten-repetition
source-grouped validation, and aggregation sensitivity analysis to the
archived benchmark workflow. All source groups in a held-out fold are
excluded from training and inner selection.

## Data

- `data/Table_S1.csv`: the 190-row, 20-column executable model table, now
  including the reviewer-requested `Source` column. Its IDs remain 1–190 in
  benchmark order, so archived split assignments remain valid. Numerical model
  fields retain the full precision previously released.
- `data/Table_S1_display.csv`: the exact numerical strings and precision of
  the author-supplied D-drive Supporting Information Table S1, with the Source
  column added and rows grouped by Source and System_ID. Both files use the
  same stable original ID; displayed rounding is not silently used for model
  fitting.
- `src/prepare_dataset.py`: standardizes the three atomic ratios and validates
  record count, experimental-system count, missingness and duplicate predictors.
- `data/source_crosswalk_190.csv`: links every stable ID to itself (`SI_ID`), its System_ID, and one of 30
  source-label groups. It serves as a check against `Table_S1.csv`.
- `documentation/Table_S1_Source_Publications.csv`: source titles and available
  identifiers. S27 is a book, S29 is a thesis, and S30 remains an unverified
  workbook title; the 30 labels must not be described as 30 journal articles.
- `data/original_212.csv` and `data/aggregation_crosswalk_190.csv`: the raw
  response measurements and full mapping behind the ten averaged profiles.
- `outputs/data_audit/`: generated atomic-ratio and data-validation audit files.

The 30 groups include the original 25 listed journal articles, additional
documents, and one source label (S30) with unverified bibliographic identity.
Source separation therefore tests transfer across workbook source labels;
it does not establish 30 independently verified journal publications.

To run only the reviewer-requested source-grouped analysis:

```bash
python src/source_grouped_validation.py
```

This writes the ten pooled results, their mean and sample SD, fold audit, and
out-of-fold predictions to `outputs/source_grouped_validation/`. The reported
XGBoost pooled R2 is -0.506 ± 0.175 (mean ± SD across ten repetitions). The
matching frozen result files are in `results/source_grouped_validation/`.

The 16 numerical predictors are `Temp`, `t_res`, `SSA`, `TPV`, `APD`, `C`, `H`,
`O`, `N`, `H/C`, `O/C`, `(O+N)/C`, `C0`, `Dose`, `pH`, and `t`. No categorical
predictor or one-hot encoding is used.

To reproduce Supporting Information Table S8, run:

```bash
python src/aggregation_sensitivity.py
```

The default runs the first two complete source-grouped five-fold repetitions.
Both training arms predict the same 212 individual measurements from held-out
sources. Results are written to `outputs/aggregation_sensitivity/` and frozen
copies are in `results/aggregation_sensitivity/`.

## Analysis workflow

1. `prepare_dataset.py`: validation and atomic-ratio standardization of the
   released 190-record model-development dataset.
2. `model_validation.py`: RF, XGBoost, GBR and LightGBM comparison using ten
   repeated record-level 8:2 splits and ten System_ID-disjoint splits.
   `source_grouped_validation.py`: ten complete source-disjoint five-fold
   repetitions, with inner model selection restricted to each outer training
   fold. It saves pooled out-of-fold metrics and a no-overlap fit audit.
   `aggregation_sensitivity.py`: paired original-212 and revised-190 training
   pools evaluated on the same held-out original measurements in the first two
   source-grouped repetitions (Supporting Information Table S8).
3. `record_level_analysis.py`: five-fold OOF training predictions, held-out test
   predictions, residual diagnostics, record-level split conformal calculations,
   and Figures 1–3.
4. `final_xai_conformal.py`: training-only final-model selection, Figure 4,
   one-point-per-record TreeSHAP (Figure 5), and original-unit PDPs (Figure 6).
5. `grouped_conformal_sensitivity.py`: repeated System_ID-disjoint comparison of
   standard and uncertainty-scaled split conformal prediction.
6. `shap_stability.py`: TreeSHAP importance and rank stability across ten
   training subsets using a fixed final XGBoost configuration.
7. `supplementary_figures.py`: archived supplementary plots and a three-panel
   Figure S3 covering record-, System_ID-, and source-grouped validation.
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

Run the available benchmark, source-grouped, and aggregation workflows:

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
- `outputs/aggregation_sensitivity/`: paired Table S8 metrics, predictions,
  and fold-level fit audit.

`figures/main/` contains Figures 1–6, and `figures/supplementary/` contains
exactly Figures S1–S5 from the current Supporting Information. `results/`
contains the frozen validation, conformal, prediction, SHAP and PDP outputs.
These files are kept separate from `outputs/`, so a clean execution does not
silently reuse them as checkpoints.

The source-grouped analysis can also be run alone:

```bash
python src/source_grouped_validation.py
```

For a short software check, use `--repetitions 1 --families XGBoost`; this
does not reproduce the reported ten-repetition mean and SD. The full run
should yield XGBoost pooled R² −0.506 ± 0.175 and RMSE 33.93 ± 2.03 mg/g
(mean ± sample SD across repetitions). Compare the generated `by_repeat.csv`
with Supporting Information Table S7 before citing the repository as a
reproduction of that analysis.

## Interpretation limits

Record-level performance describes interpolation within literature-represented
domains.  Lower performance under System_ID grouping is reported as a
limitation rather than hidden.  SHAP and PDP results describe associations
learned by the model and do not establish causal adsorption mechanisms or
experimentally verified optima.

