# Stress Insights — user guide

## Main navigation

- **My Check-in**: optional personal reflection and context snapshot.
- **Wearable Analysis**: classify compatible physiological signal windows or inspect a WESAD participant sample.
- **My Reports**: create a PDF after running a wearable analysis; review locally stored prediction history.
- **Research Lab**: model evaluation, feature explanations, signal explorer, preprocessing, and project methodology.

The app uses a single light theme. Model/sensor and optional WESAD-path settings are in the compact sidebar, not in page navigation.

## Personal check-in versus the WESAD classifier

The personal check-in is user-reported. Sleep, workload, caffeine, energy, current stress rating, and the project-created 10-item reflection are used only to calculate a descriptive self-report summary and transparent rule-based suggestions. They are not validated clinical scores.

The WESAD classifier was trained on physiological features with WESAD experimental labels (Baseline, Stress, Amusement). It does not take the user's demographic or questionnaire details as inputs. A check-in score is not merged into the model probability or risk category.

Saving check-in summaries is optional. When the user chooses **Save this summary to my local history**, the app writes a compact CSV at `data/personal_checkins.csv`. It saves summary/context fields, not the ten raw item responses. The page supports export and explicit deletion. This file is local to the machine running Streamlit; treat it as personal information and do not commit it to Git.

## Model and evaluation

The bundled `A0_final` wrist model is the default frozen WESAD artifact. Logistic Regression is the selected model (stress threshold 0.18, selected on development-only out-of-fold predictions). On the frozen held-out set S9, S14, and S16 (212 overlapping windows), the stored result is: stress recall **87.3%**, stress precision **74.3%**, stress F1 **80.3%**, and overall accuracy **68.4%**. Amusement recognition is notably weaker; see Research Lab for the full class-wise metrics.

The model was selected with participant-grouped development data; the final held-out participants are S9, S14, and S16. Overlapping 60-second windows (30-second stride) are correlated, and the test group contains only three participants. Metrics are useful for a research prototype, not proof of generalisation to an individual or clinical use.

## Run on Windows (Conda)

From the project root:

```powershell
conda activate "D:\conda-envs\wearable-stress-311"
python -m pip install -r requirements.txt
streamlit run app.py
```

For Signal Explorer or Preprocessing, open **Analysis settings → Research data location** and enter the local directory that contains the WESAD participant folders. Raw WESAD recordings are not included in the code patch or redistributed by this project.
