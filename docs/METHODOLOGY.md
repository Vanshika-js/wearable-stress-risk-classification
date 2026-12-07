# Methodology (corrected protocol)

## Labels
WESAD raw labels: 0 transient/undefined, 1 baseline, 2 stress, 3 amusement, 4 meditation, 5-7 ignored. Primary experiment: 1->Baseline(0), 2->Stress(1), 3->Amusement(2).
Windows whose majority label is not 1/2/3 are discarded (`non_primary_label`); meditation is excluded unless a separate experiment is added. Verify the label codes against the `readme.pdf` shipped with your WESAD copy.

## Data integrity
- **Participant identity.** The participant id in the file name, the parent folder and the `subject` field inside each pickle must agree; any conflict stops loading (`WesadDataError`). Two files claiming the same id are rejected. A pickle without a `subject` field is accepted with a logged warning (file name is used).
- **Signal synchronisation.** WESAD pickles contain no timestamps. Following the dataset documentation (the pickles hold synchronised chest, wrist and label streams) every channel is assumed to start at t = 0 and to run at its documented rate (wrist: BVP 64, EDA 4, TEMP 4, ACC 32 Hz; chest and labels: 700 Hz). This **cannot be verified from the files**. What is checked: each channel's duration against the label duration (warning > 2 s, error > 5 %). A residual device-clock offset would shift windows against their labels; the 80 % purity rule limits, but does not remove, that effect. No offsets are estimated or invented. For raw uploads, all signals must start within 0.5 s of each other and cover the same duration (±5 %), otherwise the file is rejected.

## Preprocessing
| Step | Detail |
|---|---|
| Missing values | non-finite -> NaN; gaps <= 2 s linearly interpolated; longer gaps stay invalid |
| Filtering with long gaps | **each contiguous valid segment is resampled and filtered independently**; gaps are never filled before filtering, so no filled value can influence a filtered valid sample (tested bit-for-bit). Valid islands shorter than a per-signal minimum (BVP/ECG/EMG 5 s, EDA/TEMP 10 s, RESP 20 s, ACC 1 s) are marked invalid. Remaining NaN in the processed signal are interpolated only so window feature code can run; the window is admitted only if its invalid share is <= 20 %, and the validity mask is preserved |
| Filters (zero-phase Butterworth) | BVP band-pass 0.5-8 Hz; ECG 0.5-40 Hz; EMG high-pass 20 Hz; EDA low-pass 1 Hz; TEMP low-pass 0.5 Hz; RESP band-pass 0.1-0.5 Hz |
| Resampling | only slow chest channels (EDA, TEMP -> 4 Hz; RESP, ACC -> 35 Hz), anti-aliased, per valid segment |
| Windows | 60 s, step 30 s, majority-label purity >= 80 % |
| Feature extraction | exceptions are **counted per signal and logged**, recorded in `extraction_report.json`; training aborts if an extractor fails on more than 5 % of windows (`--max-extraction-failure-rate`) |
| Feature quality | features that are all-NaN or constant **in the development data** are excluded from the models (`active_features`); the full schema (`feature_names`), the exclusion reasons and per-feature NaN rates are stored in the metadata, and prediction uses exactly the stored `active_features` order |

## Evaluation protocol (what is allowed to influence what)
| Decision | Data used |
|---|---|
| held-out participants | chosen by seed before anything else; **first accessed in the final evaluation phase** |
| active features | development participants only |
| hyper-parameters | participant-grouped inner CV on development participants |
| stress threshold | development nested out-of-fold predictions |
| model selection | development nested out-of-fold predictions |
| permutation importance, SHAP | development out-of-fold held-out folds only (never the final held-out participants); RF impurity importance from development training data |
| nested LOSO | development participants only; hyper-parameters **and** threshold re-selected inside every LOSO training fold |
| final test metrics | every fitted model evaluated once on the held-out participants |

Phases in `src/models/trainer.py`: 0 split and active features -> 1 per-model nested CV, threshold, final fit, nested LOSO -> 2 selection -> 3 explainability -> 4 first access to held-out data. Deployed models are the development-only models, so the held-out numbers describe exactly the models the app uses.

Fold hygiene: folds are participant-grouped (`StratifiedGroupKFold`); every split is checked by `assert_no_leakage`; fold assignments are re-shuffled deterministically (seed, seed+1, ...) until every training and validation part contains all three classes. A training part missing a class raises `FoldClassError`; a validation part missing a class is logged and stored in `fold_warnings` (pooled metrics stay valid, per-fold numbers must not be over-interpreted). Fewer than 2 participants for a grouped split raises a clear error.

## Probability calibration of the SVM
`SVC(probability=True)` and `CalibratedClassifierCV` calibrate on ordinary folds, mixing windows of one participant across calibration splits. The SVM here is `GroupCalibratedSVC`: participant ids must be passed at fit time (omitting them raises), out-of-fold decision scores are produced with participant-grouped folds, and a multinomial logistic regression on those scores yields probabilities; the final SVM is refit on all training rows. Limitation: the final SVM sees more data than each cross-fit SVM, so score scales differ slightly. The SVM requires at least two participants in every training part, and cannot be combined with `--smote` (resampling would break the grouping); both cases stop with an explicit message.

## Recall-focused selection, decision rule, risk categories
- Selection score = stress F-beta (beta = 2) x min(1, precision/floor)^2 (floor 0.6) so "predict everything as stress" cannot win.
- Decision rule: Stress if P(stress) >= t, otherwise the more probable non-stress class; overrides vs arg-max are flagged.
- Window risk: LOW < 0.35 <= ELEVATED < 0.65 <= HIGH (project-defined, unchanged). Recording risk: HIGH if >= 20 % of windows are HIGH; ELEVATED if >= 20 % are ELEVATED/HIGH; else LOW. Probabilities must be finite and in [0, 1] (otherwise `ValueError`).

## Explanations
Local explanations perturb one feature at a time to its training median. Effects are shown as percentage points of the stress score; when no feature moves the score by 0.5 points (score saturated near 0 or 1) the effect is shown on the log-odds scale and labelled so. Importance is not causation.

## Reports and history
Reports are generated only from validated, non-empty predictions whose feature rows are verified to align with prediction rows (count, window index, start time). All user-controlled text is escaped before entering ReportLab markup. Sample labels are sanitised (control characters removed, 64 characters max) but **not anonymised**: the app warns if a label looks like an e-mail, phone or ID number, and the PDF states that the label is printed as entered. History queries validate limits (1-1000) and stored values.
