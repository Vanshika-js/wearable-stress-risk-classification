# Limitations and future work
## Limitations
- 15 participants, laboratory stress protocol (TSST); results may not generalise to daily life, other devices or populations. Few held-out participants -> noisy test estimates.
- Overlapping windows are correlated; window-level metrics overstate certainty.
- Probabilities are uncalibrated model scores. Risk categories are project-defined, not clinical.
- Inter-individual variability is large; no per-person baseline normalisation is used.
- Wrist signals are motion-sensitive; chest pipeline is experimental. Chest BVP does not exist in WESAD.
- SVM calibration is participant-grouped, but the final SVM is trained on more data than the cross-fit SVMs, so score scales differ slightly.
- Synchronisation between wrist, chest and labels is assumed (not verifiable from the pickles); a residual offset would blur window labels.
- LOSO is restricted to development participants; the final held-out estimate rests on only a few participants and is noisy.
- Window-level metrics from overlapping windows overstate the effective sample size.
- Windows may contain up to 20 % interpolated/invalid samples (configurable); features from those windows are less reliable.
- The Streamlit UI has not been executed by the developer of this code; the light/dark CSS was adjusted for contrast but never viewed.
- Raw uploads must match WESAD sampling rates; other devices are rejected rather than resampled.
## Future work
Per-subject baseline normalisation, probability calibration (isotonic) evaluated by participant, frequency-domain HRV with longer windows, deep models (1D-CNN) with the same protocol,
other datasets for external validation, motion-artefact detection, confidence intervals by participant bootstrap, a Docker image.
