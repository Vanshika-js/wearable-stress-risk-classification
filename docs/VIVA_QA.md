# Viva questions and answers
**Q1. Why participant-independent evaluation?** Windows from the same person are highly correlated (and overlap). A random split puts near-copies of a test window in training, inflating scores. Grouping by participant measures generalisation to new people.
**Q2. How do you prevent leakage?** Held-out participants first and first accessed in the last phase; nested participant-grouped CV; scaler/imputer/SMOTE inside the pipeline (fit on training folds only); active features decided on development data only; threshold, model selection and explainability on development out-of-fold data only; SVM probabilities calibrated with participant-grouped folds; LOSO restricted to development participants with tuning and threshold re-done inside every fold; `assert_no_leakage` on every split. Tests destroy the held-out participants' data and verify that no development decision changes.
**Q3. Why prioritise recall and how do you stop "predict all stress"?** Missing a stress case is costlier than a false alarm here. Selection uses stress F2 with a precision-floor penalty and we report precision, FPR and FP counts.
**Q4. How does the threshold work with three classes?** Stress if P(stress) >= t, else the best non-stress class; overrides vs arg-max are flagged. t is tuned on validation predictions.
**Q5. Why 60 s windows with 30 s overlap?** Enough beats for HR/HRV and EDA responses while keeping many samples; overlap increases samples but creates correlation, which is exactly why subject-level splitting matters.
**Q6. Why not LF/HF HRV?** Needs several minutes of data for stable estimates.
**Q7. Why separate wrist and chest pipelines?** Different sensors, rates and available signals (chest has ECG/EMG/RESP, no BVP); mixing would be invalid.
**Q8. What is the label purity threshold?** The majority label must cover >= 80 % of a window; mixed windows (e.g., at protocol transitions) are discarded.
**Q9. Is the probability a real stress probability?** No: it is a model score without clinical calibration. Risk categories are project-defined.
**Q10. How do you explain predictions?** Global: RF, permutation, SHAP. Local: perturbation vs training median and SHAP. Importance is not causation.
**Q11. Why is the held-out set only 3 participants?** Only 15 exist; we also report LOSO over all 15 and per-participant spread, and say the estimate is noisy.
**Q12. Why are scores on synthetic data perfect?** The synthetic classes are trivially separable by construction; those numbers only prove the code runs and are labelled SYNTHETIC.
**Q13. Why does the recording-level risk not use the mean?** A long recording with a sustained stress episode could have a low mean; we use the share of windows at each level.
**Q14. What would you do next?** See LIMITATIONS_FUTURE.md (baseline normalisation, calibration, external datasets).

**Q15. Why was the first LOSO result not trusted, and what changed?** It reused hyper-parameters (and a threshold) selected using all development participants, so each LOSO participant had influenced those choices. Now everything is re-selected inside each LOSO training fold, and LOSO covers development participants only.
**Q16. Why is SVM calibration participant-grouped?** Ordinary calibration folds put windows of one person on both sides, making calibration over-confident for new people. We cross-fit by participant and fail loudly if groups are missing.
**Q17. Can you prove the sensors are synchronised?** No. The pickles have no timestamps; we rely on the dataset documentation, check durations, document the assumption and rely on label purity to limit the effect.
**Q18. What happens with long missing-data gaps?** Valid segments are filtered independently, gaps are never filled before filtering, short islands are discarded, windows with more than 20 % invalid samples are dropped.
**Q19. What if a feature is constant or always NaN in the training data?** It is excluded from the models (decided on development data), recorded in the metadata with its reason, and prediction uses the same stored feature list.
