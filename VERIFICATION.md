# Verification performed for this release

Date: 2026-09-20

- Every Python source file passed `python -m compileall`.
- All source modules imported successfully in the declared software stack.
- The released 190-record dataset validation pipeline was executed successfully.
- The validated modeling table contained 190 records, 149 System_ID groups,
  16 numerical predictors and no exact predictor duplicates.
- Regenerated predictor and target values were numerically identical to the
  frozen 190-record table used for the final analyses.
- Five integrity tests passed, covering atomic-ratio formulas, record counts,
  record-level proper-training/calibration/test sizes, System_ID disjointness,
  and the finite-sample conformal quantile.
- The entire workflow completed in one-configuration smoke-test mode, including
  data preparation, record-level and System_ID-grouped validation, OOF/test predictions,
  residual analysis, standard and uncertainty-scaled split conformal analyses,
  TreeSHAP, PDP, SHAP stability, Figures 1–6, supplementary figures, tables and
  the SHA-256 manifest.  Smoke-test metrics are not publication results.
- All five integrity tests passed after the end-to-end run.

The complete `--n-iter 100` workflow is intentionally not re-run during every
packaging operation because it requires many Bayesian searches. Frozen outputs
from the completed publication run are supplied under `results/`, with the
corresponding manuscript and Supporting Information graphics under `figures/`.
Independent users can regenerate them with `python run_full_analysis.py
--n-iter 100`.
