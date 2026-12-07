# Feature definitions

Generated from `src/features/definitions.py`. Every feature has a physiological or statistical rationale; HRV-type features are NaN when fewer than 8 artefact-free inter-beat intervals exist (imputed with training-fold medians). Features that are all-NaN or constant in the development data are excluded from the models at training time (recorded in the artifact metadata as `inactive_features`) while the schema below stays fixed. Frequency-domain HRV (LF/HF) is deliberately omitted because 60 s windows are too short for it. The mean of band-passed BVP/ECG is ~0 by construction and is therefore not used.

## Wrist (41 features)

| Feature | Signal | Meaning |
|---|---|---|
| `wrist_bvp_std` | BVP | Pulse-wave amplitude variability |
| `wrist_bvp_range` | BVP | Pulse-wave amplitude range |
| `wrist_bvp_n_peaks` | BVP | Number of detected pulse peaks |
| `wrist_bvp_hr_mean` | BVP | Mean heart rate from pulse peaks (bpm) |
| `wrist_bvp_hr_std` | BVP | Heart-rate variability within the window (bpm) |
| `wrist_bvp_ibi_mean` | BVP | Mean inter-beat interval (s) |
| `wrist_bvp_sdnn` | BVP | Overall heart-rate variability (SDNN, s) |
| `wrist_bvp_rmssd` | BVP | Short-term heart-rate variability (RMSSD, s) |
| `wrist_bvp_pnn50` | BVP | Share of successive beat intervals differing by >50 ms |
| `wrist_bvp_amp_mean` | BVP | Mean pulse-peak prominence |
| `wrist_bvp_valid_ibi_ratio` | BVP | Share of beat intervals that passed quality checks |
| `wrist_eda_mean` | EDA | Average skin conductance (µS) |
| `wrist_eda_std` | EDA | Variability of skin conductance |
| `wrist_eda_min` | EDA | Lowest skin conductance |
| `wrist_eda_max` | EDA | Highest skin conductance |
| `wrist_eda_range` | EDA | Skin conductance range (max - min) |
| `wrist_eda_slope` | EDA | Trend of skin conductance (µS/min) |
| `wrist_eda_diff_mean_abs` | EDA | Average rate of change of skin conductance |
| `wrist_eda_diff_std` | EDA | Variability of the rate of change of skin conductance |
| `wrist_eda_tonic_mean` | EDA | Slow (tonic) skin conductance level |
| `wrist_eda_phasic_std` | EDA | Strength of fast (phasic) skin conductance responses |
| `wrist_eda_phasic_max` | EDA | Largest fast skin conductance deviation |
| `wrist_eda_scr_count` | EDA | Number of skin conductance responses |
| `wrist_eda_scr_amp_mean` | EDA | Average amplitude of skin conductance responses |
| `wrist_temp_mean` | TEMP | Average skin temperature (°C) |
| `wrist_temp_std` | TEMP | Variability of skin temperature |
| `wrist_temp_min` | TEMP | Lowest skin temperature |
| `wrist_temp_max` | TEMP | Highest skin temperature |
| `wrist_temp_range` | TEMP | Skin temperature range |
| `wrist_temp_slope` | TEMP | Trend of skin temperature (°C/min) |
| `wrist_temp_delta` | TEMP | Skin temperature change over the window |
| `wrist_acc_x_mean` | ACC | Mean acceleration, x axis |
| `wrist_acc_y_mean` | ACC | Mean acceleration, y axis |
| `wrist_acc_z_mean` | ACC | Mean acceleration, z axis |
| `wrist_acc_x_std` | ACC | Movement variability, x axis |
| `wrist_acc_y_std` | ACC | Movement variability, y axis |
| `wrist_acc_z_std` | ACC | Movement variability, z axis |
| `wrist_acc_mag_mean` | ACC | Mean acceleration magnitude |
| `wrist_acc_mag_std` | ACC | Variability of acceleration magnitude |
| `wrist_acc_mag_max` | ACC | Peak acceleration magnitude |
| `wrist_acc_intensity` | ACC | Movement intensity (mean absolute change of magnitude) |

## Chest (49 features)

| Feature | Signal | Meaning |
|---|---|---|
| `chest_ecg_n_beats` | ECG | Number of detected heart beats |
| `chest_ecg_hr_mean` | ECG | Mean heart rate from ECG (bpm) |
| `chest_ecg_hr_std` | ECG | Heart-rate variability within the window (bpm) |
| `chest_ecg_ibi_mean` | ECG | Mean R-R interval (s) |
| `chest_ecg_sdnn` | ECG | Overall heart-rate variability (SDNN, s) |
| `chest_ecg_rmssd` | ECG | Short-term heart-rate variability (RMSSD, s) |
| `chest_ecg_pnn50` | ECG | Share of successive R-R intervals differing by >50 ms |
| `chest_ecg_r_amp_mean` | ECG | Mean R-peak amplitude |
| `chest_ecg_std` | ECG | ECG signal variability |
| `chest_ecg_valid_ibi_ratio` | ECG | Share of R-R intervals that passed quality checks |
| `chest_resp_rate_bpm` | RESP | Breathing rate (breaths/min) |
| `chest_resp_interval_std` | RESP | Irregularity of breathing intervals (s) |
| `chest_resp_amp_mean` | RESP | Mean breath amplitude |
| `chest_resp_std` | RESP | Respiration signal variability |
| `chest_resp_n_breaths` | RESP | Number of detected breaths |
| `chest_emg_rms` | EMG | Muscle activity (RMS) |
| `chest_emg_mean_abs` | EMG | Mean absolute muscle activity |
| `chest_emg_std` | EMG | Muscle activity variability |
| `chest_emg_p95_abs` | EMG | High-end (95th percentile) muscle activity |
| `chest_eda_mean` | EDA | Average skin conductance (µS) |
| `chest_eda_std` | EDA | Variability of skin conductance |
| `chest_eda_min` | EDA | Lowest skin conductance |
| `chest_eda_max` | EDA | Highest skin conductance |
| `chest_eda_range` | EDA | Skin conductance range (max - min) |
| `chest_eda_slope` | EDA | Trend of skin conductance (µS/min) |
| `chest_eda_diff_mean_abs` | EDA | Average rate of change of skin conductance |
| `chest_eda_diff_std` | EDA | Variability of the rate of change of skin conductance |
| `chest_eda_tonic_mean` | EDA | Slow (tonic) skin conductance level |
| `chest_eda_phasic_std` | EDA | Strength of fast (phasic) skin conductance responses |
| `chest_eda_phasic_max` | EDA | Largest fast skin conductance deviation |
| `chest_eda_scr_count` | EDA | Number of skin conductance responses |
| `chest_eda_scr_amp_mean` | EDA | Average amplitude of skin conductance responses |
| `chest_temp_mean` | TEMP | Average skin temperature (°C) |
| `chest_temp_std` | TEMP | Variability of skin temperature |
| `chest_temp_min` | TEMP | Lowest skin temperature |
| `chest_temp_max` | TEMP | Highest skin temperature |
| `chest_temp_range` | TEMP | Skin temperature range |
| `chest_temp_slope` | TEMP | Trend of skin temperature (°C/min) |
| `chest_temp_delta` | TEMP | Skin temperature change over the window |
| `chest_acc_x_mean` | ACC | Mean acceleration, x axis |
| `chest_acc_y_mean` | ACC | Mean acceleration, y axis |
| `chest_acc_z_mean` | ACC | Mean acceleration, z axis |
| `chest_acc_x_std` | ACC | Movement variability, x axis |
| `chest_acc_y_std` | ACC | Movement variability, y axis |
| `chest_acc_z_std` | ACC | Movement variability, z axis |
| `chest_acc_mag_mean` | ACC | Mean acceleration magnitude |
| `chest_acc_mag_std` | ACC | Variability of acceleration magnitude |
| `chest_acc_mag_max` | ACC | Peak acceleration magnitude |
| `chest_acc_intensity` | ACC | Movement intensity (mean absolute change of magnitude) |
