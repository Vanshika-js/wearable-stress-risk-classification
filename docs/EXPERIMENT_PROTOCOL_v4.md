# Reduced experiment protocol v4 (implemented; deadline scope)

Replaces protocol v3 for the project deadline. **Descoped (not implemented, not approved): Stage 1b diagnostics, Track 1b (A4 adaptive baseline), Track 2 (dedicated calibration, calibration detection, oracle calibration).**

## Fixed
Participants from `experiments/stage0_split.json` (byte-identical to the approved Stage 0 file, seed 42, SHA-256 f3768fa6...): 12 development (S2, S3, S4, S5, S6, S7, S8, S10, S11, S13, S15, S17), 3 final-test (**S9, S14, S16**). Windows 60 s / step 30 s / purity 0.8; wrist only; Logistic Regression primary, Random Forest secondary.

## Arms (identical participants, identical windows, identical folds)
| Arm | Definition | Role |
|---|---|---|
| A0 | existing 41 absolute wrist features | reference |
| A1 | the 25 scale-free features exactly as pre-registered in v2 (`src/features/feature_sets.py`; not modified using Stage 1 results) | candidate |
| A0r | A0 minus ACC axis means, TEMP mean/min/max, BVP std/range/amp_mean (32 features) | ablation control |
| A_time | elapsed window time only (Logistic Regression) | control, never a contender |
All features are row-wise functions of the same window's existing features (`eps` = 0.05 uS): **no labels, no other rows, no other participants, no data-derived statistic.** Labels are used only as targets, to decide which windows are evaluated (primary label, purity >= 0.8) and for metrics.

## Validation
Nested leave-one-participant-out on the 12 development participants. Inside every outer training fold: median imputation, a fold-local selector (drops constant/all-NaN columns, then redundancy |Spearman| >= 0.95 with the first-listed feature winning), scaling, hyper-parameter tuning by participant-grouped inner CV, and the stress threshold (stress F2 with precision floor 0.6) chosen on inner out-of-fold predictions. A fingerprint of every fold (held-out participant, training participants, inner partition) is identical for all arms and models; the runner stops if not. The redundancy filter is applied to every arm, including A0, so the comparison is fair (the pilot A0 had no such filter).

## Reporting and decision (existing criteria)
Per participant: stress precision, recall, F1, F2, macro F1, accuracy, ROC-AUC, threshold; pooled values; participant-level bootstrap intervals; Wilcoxon p with Holm correction. Contrasts: **C1 A1 vs A0 (primary)**, C2 A0r vs A0, C3 A1 vs A0r. A candidate qualifies only if (R1) median per-participant stress F2 gain >= +0.05, (R2) at least 2/3 of participants not worse, (R3) worst-participant stress recall not lower by more than 0.05, (R4) pooled stress AUC not lower by more than 0.02, (R5) Random Forest moves in the same direction, and (R6) pooled AUC exceeds the A_time control by at least 0.05. If C1 does not qualify, **A0 stays**. No model is chosen on pooled window-level metrics alone.

## Final test (S9, S14, S16)
Never read before `FREEZE.json` exists (extraction, `train.py` and `run_experiments.py` all enforce this). The freeze records the arm, the protocol hash, the SHA-256 of the development results and a fingerprint of the experiment code; `final` refuses if any changed, runs once, and writes new artifacts to `models/real/wrist__<arm>_final` (pilot artifacts are never overwritten).

## What this does not show
12 development participants with overlapping windows; only intervals and effect sizes are meaningful. Synthetic tests prove code behaviour and isolation rules, not performance. A1's membership was fixed before Stage 1, so a weak A1 is reported as such.
