# Correction log (scientific / ML / data / software-quality phase)

Scope: targeted corrections to the existing project; architecture, UI and features preserved. **No real WESAD training was run.** All tests use synthetic data and therefore verify code paths and isolation rules, not scientific performance.

## 1. Identified problems and what was done
Items marked (new) were not in the audit; they were found while inspecting the code.

| # | Problem | Severity | Correction |
|---|---|---|---|
| A1 | SVM probability calibration used ordinary folds (windows of one participant on both sides) | high | `GroupCalibratedSVC`: participant-grouped cross-fitted calibration; groups mandatory (no silent fallback); `--smote` + SVM rejected; calibration folds recorded and verified disjoint |
| A2 | LOSO reused hyper-parameters tuned on all development participants (and a threshold chosen on all development out-of-fold predictions) | high | nested LOSO: hyper-parameters **and** threshold re-selected inside each LOSO training fold; LOSO restricted to development participants; pooled with per-fold thresholds |
| A3 (new) | LOSO included the final held-out participants as folds although they are meant to stay untouched | high | LOSO covers development participants only |
| A4 | Permutation importance and SHAP used the held-out test data | high | computed on development out-of-fold held-out folds; trainer reorganised into phases, held-out data first accessed in phase 4; tests prove no development decision changes when held-out data is destroyed |
| A5 | Class-less training/validation folds not detected | medium | `check_fold_classes`, deterministic re-shuffle to find complete folds, `FoldClassError`, recorded `fold_warnings`, development-class check, minimum-participants error |
| B1 | Participant id inside pickle never compared with file/folder | high | identity verification, duplicate-id rejection |
| B2 | Synchronisation assumption undocumented | medium | documented (`config.SYNCHRONIZATION_NOTE`, methodology, validation report, app text); duration checks; stricter raw-upload start/duration checks; nothing invented |
| B3 | Long gaps filled before filtering, contaminating neighbouring valid samples | high | per-valid-segment resampling and filtering; short islands invalid; validity masks preserved |
| B4 | Extraction failures silently turned into NaN; all-NaN/constant features not handled | medium | per-signal failure counts, one log per signal, report, abort above 5 %; development-only inactive-feature detection with stored `active_features`, fixed schema and hash check |
| C1-C9 | Reporting: empty predictions, column/field validation, row alignment, markup injection, risk-key validation, chart bounds, participant counts, identifier claims, history validation | medium | `validate_prediction_frame`, `validate_report_data`, alignment checks, `_esc` escaping, risk validation, A4 bounds tests, report states total/development/held-out counts and the sample's status, sample labels sanitised and **not** described as anonymous, history limit/value validation |
| D1 | Mojibake risk in feature descriptions | low | non-ASCII source characters replaced by escapes/ASCII; PDF substitutes ASCII for the micro sign |
| D2 | Low-contrast / dark-mode input styling | low | muted colour darkened; widget backgrounds/text now follow the theme (**not viewed visually**) |
| D3 | Risk categorisation accepted invalid probabilities | medium | finite and [0, 1] enforced (rounding noise clipped) |
| D4 | Training/inference consistency not enforced | medium | schema hash, width check, stored feature order, tests (column order, NaN == median, raw path == training path) |
| N1 (new) | Report "What drove this result" section appeared twice after my first edit; caught by rendering the PDF | medium | fixed; test asserts a single occurrence (needs `pdftotext`) |
| N2 (new) | Saturated windows displayed all effects as "+0.0 pp" | low | log-odds fallback, labelled |
| N3 (new) | `--reuse-features` could silently reuse features made with other window settings | medium | settings record next to cached features, mismatch refused |
| N4 (new) | Overall recording risk used the mean (hid sustained stress) - fixed earlier, now also covered by validation | - | unchanged rule, tests kept |

## 2. Files modified (35) and added (4)
Added: `src/features/diagnostics.py`, `src/reporting/identifiers.py`, `tests/test_corrections_ml.py`, `tests/test_corrections_data_reporting.py`.

Modified: `README.md`, `config.py`, `train.py`, `scripts/export_results.py`, `app_pages/{explainability,model_performance,prediction,reports}.py`, `src/data/{raw_csv,wesad_loader}.py`, `src/evaluation/{metrics,splits}.py`, `src/explainability/explain.py`, `src/features/{definitions,extractor,signal_features}.py`, `src/models/{registry,trainer}.py`, `src/prediction/{decision,predictor,risk}.py`, `src/preprocessing/{filters,pipeline}.py`, `src/reporting/{builder,history,pdf_report}.py`, `src/ui/theme.py`, `tests/test_prediction_reporting.py`, `docs/{FEATURES,LIMITATIONS_FUTURE,METHODOLOGY,TESTING,VIVA_QA}.md`.
The complete corrected files are in the ZIP; `corrections.patch` is the unified diff against the previous version.

## 3. Corrected evaluation methodology (short)
1. Choose held-out participants by seed; do not look at them again until the end.
2. On development participants only: decide active features; for each model run nested participant-grouped CV (inner folds tune, outer folds give out-of-fold probabilities); choose the stress threshold on those out-of-fold probabilities; refit on all development participants; run nested LOSO re-doing tuning and thresholding in each fold.
3. Select the model from development validation results; compute permutation importance and SHAP on development out-of-fold folds.
4. Evaluate every fitted model once on the held-out participants. These numbers (few participants, noisy) are the primary estimate; nested LOSO over development participants shows participant-to-participant spread.
5. SVM probabilities use participant-grouped calibration; folds always contain all classes or the run stops/warns visibly.

## 4. Test results (this correction phase, synthetic data, Python 3.12, scikit-learn 1.9)
- Ran **103** tests: **103 passed, 0 failed, 0 errors**.
- **Skipped: 0** in the development sandbox. `test_explanation_section_appears_exactly_once_in_pdf` skips automatically on machines without poppler's `pdftotext` (typical on Windows); expect 1 skipped there.
- Python warnings during the run: none. Log warnings (expected, produced on purpose by tests): feature-extraction failure messages, fold-class warnings, inactive-feature notices, "shap not installed" (sandbox only).
- Previously 47 tests; 56 added/updated for the corrections.
- Also run: an end-to-end `python train.py --synthetic --fast` with logreg, rf, svm, extra_trees including nested LOSO, and `scripts/export_results.py`; both completed.

## 5. Still unverified (needs your machine / real WESAD)
- [ ] The Streamlit app (all pages, light/dark contrast, Plotly rendering) has never been launched by the developer of this code.
- [ ] Real WESAD loading: pickle layout, `subject` field, channel names (`Temp`, `Resp`), units and plausible ranges (warnings in the validation report).
- [ ] Label codes against your WESAD `readme.pdf`; synchronisation statement against the same document.
- [ ] Per-participant window counts, purity-discard rates and NaN rates in `data/processed/real/extraction_report.json`; extraction failure rates below 5 %.
- [ ] Which features end up in `inactive_features` on real data (should be none or very few).
- [ ] Fold warnings (`results.json -> fold_warnings`): missing classes in validation folds.
- [ ] Runtime and memory of nested LOSO + SVM with the real window counts (use `--no-loso` or `--models` to reduce).
- [ ] XGBoost, LightGBM and SHAP code paths (never executed by the developer of this code; fallbacks were).
- [ ] Whether the selected threshold satisfies the precision floor (`threshold_info.floor_satisfied`) and how far held-out recall is from development recall.
- [ ] Held-out result with only a few participants is noisy: read it together with the nested-LOSO spread. No performance claim is supported until you have run this.

## 6. PowerShell
No new dependencies were added; `requirements.txt` is unchanged.
```powershell
cd path\to\wearable-stress-risk-classification
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pytest                      # or: python -m unittest discover -s tests -t .
# when you are ready (NOT run by the developer of this code):
python train.py --data-path "D:\datasets\WESAD"
python scripts\export_results.py
streamlit run app.py
```
If script execution is blocked: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` before activating the environment.
