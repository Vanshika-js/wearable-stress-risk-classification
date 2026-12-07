WEARABLE-SIGNAL STRESS-RISK CLASSIFICATION
Smart India Hackathon 2026 | Problem ID: SIH26186
=================================================

PROJECT OVERVIEW
----------------
This project is an experimental research prototype for classifying wearable
physiological-signal windows into three WESAD-derived classes:

    0 - Baseline
    1 - Stress
    2 - Amusement

The current Streamlit application is configured to use the saved wrist-only
XGBoost model variant:

    wrist_xgb_selected

The project compares wrist, chest, and combined sensor configurations in its
research/experiment artifacts. The current dashboard prediction workflow uses
the wrist model. The model analyses engineered features extracted from
physiological signals; it does not directly read a smartwatch or connect to
Bluetooth devices.

IMPORTANT DISCLAIMER
--------------------
This is an experimental research prototype. It is not a clinically validated
medical device and does not diagnose stress or any medical/psychological
condition. Model scores are not calibrated clinical probabilities. LOW,
ELEVATED, and HIGH are project-defined categories, not clinical thresholds.
Do not use the output to make health decisions.

CURRENT APPLICATION MODULES
---------------------------
Run the application with:

    streamlit run app.py

The dashboard currently provides these five modules:

1. Feature Input Prediction
   Enter the model's pre-extracted feature values for one sample/window.
   These are not raw sensor readings. Values must use the same feature
   definitions, units, and processing procedure as the model's training data.

2. CSV Upload Prediction
   Upload a CSV containing the model's pre-extracted feature columns.
   Each row represents one feature window. The uploaded CSV must contain all
   required model feature columns with their exact names.

3. Best Model Performance
   View the saved evaluation results for the selected model artifact.

4. Compare Four Models
   View the available four-model development comparison.

5. Project & Methods
   Review the dataset, methodology, architecture, and limitations.

The dashboard navigation is defined in app_pages/dashboard.py and app.py.
Other files under app_pages may contain standalone or legacy functionality
that is not currently connected to the dashboard.

WHAT THE CURRENT APP DOES NOT DO
--------------------------------
- It does not connect directly to a smartwatch over Bluetooth.
- It does not automatically download data from Apple Health, Samsung Health,
  Garmin, Fitbit, or another manufacturer's cloud/app.
- It does not guarantee that a PDF report contains the raw sensor samples
  needed by the model.
- It does not convert arbitrary consumer-watch exports into WESAD-compatible
  raw signals.
- The current dashboard's CSV Upload Prediction module expects engineered
  feature columns, not an arbitrary PDF or raw watch export.

A consumer wearable may provide only summaries (for example, average heart
rate) rather than continuous raw BVP/PPG, EDA, temperature, and accelerometer
signals. Summary values cannot be used to reconstruct missing raw signals.
Device-specific compatibility must be verified before claiming support.

DATASET
-------
The research pipeline is built around WESAD (Wearable Stress and Affect
Detection), described by Schmidt et al. (ICMI 2018).

WESAD includes 15 participants (S2-S17, excluding S1 and S12) with:
- Wrist Empatica E4 channels: BVP, EDA, TEMP, and 3-axis ACC.
- Chest RespiBAN channels: ECG, EDA, EMG, RESP, TEMP, and 3-axis ACC.

Documented raw sampling rates used in config.py:
- Wrist: BVP 64 Hz; EDA 4 Hz; TEMP 4 Hz; ACC 32 Hz.
- Chest: ECG, EMG, EDA, TEMP, RESP, and ACC at 700 Hz.
- Labels: 700 Hz.

The project maps the primary WESAD labels into three model classes:
raw label 1 -> Baseline; raw label 2 -> Stress; raw label 3 -> Amusement.
Transient, meditation, and ignored labels are not part of this three-class
experiment. Refer to config.py and the WESAD dataset documentation for the
project's label definitions.

The original WESAD recordings are not redistributed with this project.
Obtain the dataset separately and comply with its licence. The project may
include processed feature tables and model/evaluation artifacts.

WINDOWING AND FEATURE EXTRACTION
--------------------------------
The configured preprocessing uses:
- Window length: 60 seconds.
- Step length: 30 seconds.
- Overlap: 30 seconds.
- Minimum label purity: 80 percent.

A 60-second window contains many raw samples because each channel has its own
sampling rate. The feature extractor calculates numerical summaries from the
samples in that window. For the wrist pipeline, the resulting engineered
feature vector is supplied to the wrist model.

The 60-second window is not one raw value per second. It is a segment of
continuous sensor measurements. Each feature value describes that segment.

PROJECT STRUCTURE
-----------------
Important top-level files and folders:

    app.py                  Streamlit application entry point
    config.py               Central project, sensor, label, and preprocessing
                            configuration
    train.py                Offline model training and artifact generation
    run_experiments.py      Research experiment workflow
    requirements.txt        Python dependencies
    app_pages/              Streamlit dashboard modules/pages
    src/data/               Data loading, parsing, and validation
    src/preprocessing/      Signal preprocessing and windowing
    src/features/           Window-level feature extraction and schemas
    src/models/             Model artifact management
    src/evaluation/         Evaluation utilities
    src/prediction/         Prediction and risk logic
    src/reporting/          Report generation/history support
    src/ui/                 Shared UI components, state, and styling
    models/                 Saved model pipelines and metadata
    data/                   Processed data and local application history
    experiments/            Experiment outputs and comparisons
    tests/                  Automated tests
    docs/                   Methodology and project documentation
    reports/                Generated reports
    logs/                   Application/training logs

The exact contents depend on the project snapshot and the experiments that
have been run. Do not delete model artifacts, experiment results, processed
data, or test files merely because they are not imported by app.py.

INSTALLATION
------------
Recommended: Python 3.11 in a virtual environment. The requirements file
pins scikit-learn to 1.9.1 because the saved joblib pipelines were serialized
with that version.

Windows PowerShell:

    cd "D:\wearable-stress-risk-classification-v4.1"
    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt

If you already use a Conda environment, activate that environment instead
of creating a second environment:

    conda activate "D:\conda-envs\wearable-stress-311"
    cd "D:\wearable-stress-risk-classification-v4.1"
    pip install -r requirements.txt

RUN THE APPLICATION
-------------------
From the project root, with the intended Python environment activated:

    streamlit run app.py

If Streamlit reports that the selected wrist XGBoost artifact is missing or
is not an XGBoost-best artifact, do not silently substitute another model.
Check that the expected saved artifact directory and metadata are present:

    models/real/wrist__wrist_xgb_selected/

The app checks the saved artifact metadata and expects XGBoost as the selected
model. Keep the model files and their metadata together.

TRAINING (OPTIONAL; NOT REQUIRED TO OPEN A VALID SAVED MODEL)
-------------------------------------------------------------
Training is an offline workflow and is separate from running the Streamlit
app. The raw WESAD dataset must be downloaded separately.

Examples from the project training interface:

    python train.py --data-path "D:/datasets/WESAD"
    python train.py --data-path "D:/datasets/WESAD" --sensors wrist

The default training command processes both configured sensor pipelines.
Use --sensors wrist to train only the wrist pipeline. Review train.py --help
and docs/METHODOLOGY.md before running a new experiment. Training can require
substantial memory and time.

Synthetic interface/testing data can be generated with:

    python train.py --synthetic --fast

Synthetic artifacts are for interface/code-path testing only. They must never
be presented as real WESAD results or used for research conclusions.

TESTS
-----
Run the automated test suite from the project root:

    python -m pytest

Alternatively:

    python -m unittest discover -s tests -t .

Passing synthetic-data tests demonstrates that tested code paths execute;
it does not establish real-world smartwatch performance or clinical validity.

INPUT EXPECTATIONS
------------------
Feature Input Prediction:
- Enter already-extracted values for every feature required by the saved model.
- Do not enter raw per-sample sensor readings in these fields.
- Do not use arbitrary values or training-data median defaults as a real
  person's measurements.

CSV Upload Prediction:
- One row per feature window.
- Include every required feature column with its exact model feature name.
- Additional metadata columns may be included only if the prediction schema
  accepts them; check the in-app Required CSV schema section.
- Use the same feature extractor, units, sampling assumptions, and windowing
  procedure used to create the model's training features.

A raw sensor file and an engineered feature CSV are different inputs:
- Raw sensor file: timestamped measurements from the device.
- Feature CSV: calculated values for each analysis window.

Do not rename summary heart-rate columns to BVP or fabricate EDA, temperature,
or accelerometer signals. If a device export lacks required raw channels,
the current WESAD-trained model cannot validly process it as if those channels
were present.

PREDICTION INTERPRETATION
-------------------------
The model returns a predicted class and class scores for each supplied
feature window. The app may also calculate project-defined risk categories
from stress scores and thresholds.

Interpret the outputs separately:
- Predicted class: the class selected by the classifier.
- Stress score/probability: the model's score for the Stress class; it is not
  necessarily a calibrated real-world probability.
- Risk category: a project-defined summary based on configured thresholds.
- Confidence: a model-derived measure of separation between class scores,
  not a guarantee that the prediction is correct.

Adjacent 60-second windows with a 30-second step overlap. Their predictions
are therefore not independent observations.

PRIVACY AND LOCAL FILES
-----------------------
Application data and history may be written under the project directory,
including data/history.sqlite3, logs/, reports/, and optional check-in data.
Review the relevant code and local settings before using the application
with sensitive personal recordings. Do not upload private health data to
services or share generated reports without the data owner's permission.

RESEARCH LIMITATIONS
--------------------
- WESAD contains only 15 participants and uses a controlled laboratory
  protocol; this is not equivalent to everyday smartwatch use.
- The current model was developed from WESAD wrist data and must be validated
  on recordings from each intended consumer device before making claims about
  that device.
- Consumer watch exports may not expose raw signals or the required sampling
  rates.
- The model classifies physiological patterns associated with WESAD labels;
  it does not directly measure a person's subjective emotional state.
- Model scores are not calibrated clinical probabilities.
- The project has not established clinical validity.

RECOMMENDED DEVELOPMENT PRACTICE
--------------------------------
Before changing the project:
1. Keep a backup of the complete working project and saved artifacts.
2. Run the existing test suite.
3. Make one change at a time.
4. Re-run relevant tests and manually test the Streamlit page.
5. Record changes to feature definitions, preprocessing, model artifacts,
   and evaluation protocol.
6. Do not use held-out test participants for feature selection or tuning.

For consumer wearable integration, first select one specific watch model and
inspect its documented export/API. Confirm that it provides compatible raw
signals before implementing an adapter. A PDF summary is not automatically
a valid model input.

KEY FILES TO READ
-----------------
- config.py
- app.py
- app_pages/dashboard.py
- app_pages/feature_input.py
- app_pages/csv_prediction.py
- app_pages/about.py
- train.py
- docs/METHODOLOGY.md
- requirements.txt

END
