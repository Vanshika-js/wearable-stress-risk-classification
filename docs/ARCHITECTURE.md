# Architecture

```mermaid
flowchart LR
  subgraph Offline["Offline: python train.py --data-path ..."]
    A[WESAD S*.pkl] --> B[Loader + validation]
    B --> C[Clean / filter / resample]
    C --> D[Windowing + label purity]
    D --> E[Feature extraction + validation]
    E --> F[Participant-independent training<br/>nested CV, threshold, selection]
    F --> G[Held-out test + LOSO]
    F --> H[Explainability]
  end
  G --> M[(models/real/sensor/)]
  H --> M
  E --> P[(data/processed/real/)]
  subgraph App["Streamlit app (never trains)"]
    M --> S[StressPredictor]
    P --> S
    U[Uploads: feature CSV / raw CSV] --> V[Schema validation] --> S
    S --> W[Standard view]
    S --> X[Advanced view]
    S --> R[PDF report + SQLite history]
  end
```

## Data flow of one prediction
Raw CSV -> `parse_raw_csv` -> `preprocess_signals` -> `segment_and_extract` (same code as training, config read from `metadata.json`) -> feature frame ->
`validate_feature_frame` -> saved sklearn Pipeline (imputer -> scaler -> model) -> probabilities -> `decide` (stress threshold) -> risk category + confidence -> explanation.

## Key decisions
- Training is a separate script; artifacts (models, metadata, thresholds, feature definitions, preprocessing config, predictions) are the only coupling to the app.
- One `StressPredictor` serves both views, so Standard view cannot diverge from the validated pipeline.
- Wrist and chest are fully separate pipelines with prefixed feature names (`wrist_*`, `chest_*`).
- Synthetic and real artifacts live in different folders (`models/synthetic`, `models/real`) and are labelled everywhere.
