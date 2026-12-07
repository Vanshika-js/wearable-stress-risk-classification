# Testing
Run: `python -m pytest` (see the counts in docs/CORRECTION_LOG.md; roughly 2 minutes on synthetic data). Tests use only generated synthetic signals and never touch WESAD.

| Area | Tests |
|---|---|
| Dataset loading | pickle round-trip in WESAD structure, missing/empty folder, malformed pickle, validation errors, raw CSV schema (valid, wrong rate, missing signal/columns) |
| Signal preprocessing | gap interpolation, inf handling, band-pass behaviour, resampling length, long-gap window discard, chest resampling |
| Window segmentation | overlap/boundary, label purity |
| Label mapping | only labels 1/2/3 retained, meditation/transient excluded, purity threshold respected |
| Feature extraction | registry/columns match, wrist/chest prefixes disjoint, physiological sanity, HRV artefact rejection, feature validation |
| Train/test separation | deterministic held-out participants, fold disjointness, every window tested once, leakage detection, LOSO, trainer test participants never in development |
| Model prediction/probabilities | probabilities sum to 1, reloaded artifacts reproduce training probabilities exactly, threshold monotonicity |
| Risk categorisation | boundaries, config validation, sustained-episode rule |
| PDF report | PDF built from a real prediction, required fields enforced, history persistence |

Not covered by automated tests: the Streamlit UI (interactions must be checked manually, see README section 6), real WESAD data, XGBoost/LightGBM/SHAP code paths (libraries were not installable in the development sandbox; fallbacks were tested).

## Added in the correction phase (tests/test_corrections_ml.py, tests/test_corrections_data_reporting.py)
| Correction | Tests |
|---|---|
| Participant-grouped SVM calibration | calibration folds disjoint by participant and cover everyone; groups mandatory; trainer records the check; `--smote` rejected; too-few-participants error; deprecated `SVC(probability=True)` not used |
| LOSO isolation | LOSO covers development participants only; a held-out participant's own fold choices (hyper-parameters, threshold) are unchanged when that participant's data is destroyed |
| Final test-set isolation | destroying the held-out participants' data changes **no** development decision (best model, thresholds, parameters, out-of-fold predictions, importance tables, feature statistics), only the final held-out metrics |
| Missing-class folds | training-fold missing class raises; validation-fold missing class warns and is recorded; unfixable splits raise; development without a class rejected |
| Participant identity | pickle/file/folder mismatch, duplicates, matching case |
| Synchronisation | alignment report, duration discrepancy, raw-upload start/duration checks |
| Long-gap filtering | values before a gap bit-identical when later data is corrupted; no values invented in gaps; short islands excluded; resampled segments aligned; window features unaffected |
| Extraction diagnostics | failures counted/logged once/stored; health check aborts training; tolerated rate; merge round-trip |
| Active features / consistency | all-NaN and constant features excluded using development data only; schema metadata unchanged; identical feature order; column-order and inactive-column independence; NaN == median imputation; raw-signal path equals training features; schema-hash and width mismatch detected; stale feature cache refused |
| Reporting | empty predictions, invalid tables/fields, row alignment, nested-field validation (14 cases), markup escaping (with negative control), unknown risk category, chart bounds on A4, participant counts/status, log-odds effects, section appears once in PDF |
| Validation | risk probabilities (NaN, inf, out of range, rounding tolerance), identifiers, history limits and values |

**Skipped tests:** `test_explanation_section_appears_exactly_once_in_pdf` is skipped when poppler's `pdftotext` is not installed (it is not available by default on Windows).


## Added for the reduced experiment (v4)
`tests/test_feature_sets.py` (19): A1 exactly the pre-registered 25 names and formulas, A0r/A_time definitions, formulas, non-finite handling, **labels / purity / participant ids / other rows cannot change any feature**, gain invariance of the scale-free features, fold-local selector (training rows only, first-listed wins, defaults unchanged), selector-aware explanation helpers, trainer with feature sets and explicit test participants, variant artifacts never overwritten, predictor reproduces training probabilities from raw window features.
`tests/test_experiments.py` (18): recorded split byte-identical and tamper-proof, freeze guard, decision criteria R1-R6 (each can block), Holm, development extraction opens only development files (final-test files deliberately unreadable), identical windows and fold fingerprints across arms, nested-LOSO participant separation, per-participant reporting, label-independent matrices on the real feature table, pilot artifacts byte-identical, final refused before freeze and after any change, single final evaluation, final model reproduces its held-out probabilities through the predictor, `train.py` guards (tag required, wrist only, never overwrites, refuses final-test participants before a freeze).
