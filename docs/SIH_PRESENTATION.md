# SIH presentation content (fill the numbers from docs/RESULTS.md after your real run)
1. **Title:** Wearable-Signal Stress-Risk Classification, SIH26186.
2. **Problem:** detect elevated stress patterns from wearable signals without missing high-risk cases; not a diagnosis.
3. **Data:** WESAD, 15 participants, wrist (BVP, EDA, TEMP, ACC) and chest (ECG, EDA, EMG, RESP, TEMP, ACC).
4. **Pipeline:** validate -> filter -> 60 s windows (30 s overlap, 80 % purity) -> physiological features -> models.
5. **Integrity:** participant-independent evaluation, nested CV, held-out participants, no preprocessing leakage.
6. **Models:** Logistic Regression, Random Forest, SVM, Extra Trees, XGBoost, LightGBM (or HistGradientBoosting).
7. **Recall-first selection:** F2 + precision floor, validation-tuned stress threshold, adjustable in the app.
8. **Results:** [paste from docs/RESULTS.md: held-out stress recall / precision / F1, LOSO spread, wrist vs chest].
9. **Explainability:** RF, permutation, SHAP, local explanations in plain language.
10. **Product:** Standard and Advanced views, light/dark themes, stress timeline, risk categories, PDF reports, local history.
11. **Responsible use:** experimental, no diagnosis, uncalibrated scores, small dataset.
12. **Next steps:** baseline normalisation, calibration, external validation, deep models.
