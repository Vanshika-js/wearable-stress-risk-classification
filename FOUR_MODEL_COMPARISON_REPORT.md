# Four-model comparison — development-only, A0 wrist features

## Status
Completed a nested leave-one-participant-out comparison using the **12 development participants only** (837 windows, 41 registered wrist features). Final-test participants S9, S14, and S16 were excluded from this run.

The comparison uses the project's participant-grouped inner tuning and per-fold threshold selection for stress F2 with a minimum stress-precision floor of 0.60. It reports the development OOF result, not a new independent final test.

## Results

| Model | Median participant stress F2 | Median participant stress recall | Pooled stress precision | Pooled stress recall | Pooled accuracy | Pooled macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression (logreg) | 0.940 | 1.000 | 0.752 | 0.932 | 0.716 | 0.667 |
| Random Forest (rf) | 0.933 | 0.977 | 0.738 | 0.948 | 0.746 | 0.640 |
| Support Vector Machine (RBF, participant-grouped calibration) (svm) | 0.952 | 1.000 | 0.751 | 0.904 | 0.732 | 0.681 |
| XGBoost (xgboost) | 0.957 | 1.000 | 0.893 | 0.964 | 0.780 | 0.715 |

## Development ranking
Ranked by median participant stress F2, then median participant stress recall:

1. **XGBoost** (`xgboost`)
2. Support Vector Machine (RBF, participant-grouped calibration) (`svm`)
3. Logistic Regression (`logreg`)
4. Random Forest (`rf`)

XGBoost is the strongest **development candidate** in this comparison. Its pooled development OOF accuracy is 78.0%, stress recall 96.4%, stress precision 89.3%, and macro F1 0.715.

## Important qualification
- These are development-only OOF estimates; overlapping windows are correlated. Treat participant-level results as the meaningful comparison.
- The original S9/S14/S16 final-test results had already been run for the frozen Logistic Regression and Random Forest experiment. Do **not** claim this four-model run is a new final test.
- Do not replace the app's frozen Logistic Regression artifact yet. The app's artifact metadata, predictor loading, and deployment selection need a controlled update after the model-selection decision and validation.
- No existing project files or model artifacts were overwritten.

## Leakage correction during execution
An initial exploratory run accidentally included metadata columns (`label_raw` and `purity`) in the candidate feature matrix and produced implausibly perfect scores. I discarded that output. The final run uses the project's registered physiological feature names only (`src/features/definitions.py`), excluding all label-derived and window metadata columns. Only the corrected run above is retained in this package.

## Files
- `scripts/compare_four_models_dev.py` — reproducible script.
- `experiments/four_model_dev_A0_20261130/four_model_dev_results.json` — full summary.
- `experiments/four_model_dev_A0_20261130/model_summary.csv` — compact comparison.
- `experiments/four_model_dev_A0_20261130/per_participant_*.csv` — per-subject metrics.
- `experiments/four_model_dev_A0_20261130/oof_loso_*.csv` — participant-held-out OOF predictions.
- `experiments/four_model_dev_A0_20261130/SOURCE_AND_PROTOCOL.txt` — source hash and protocol.
