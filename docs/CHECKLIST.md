# File checklist (tick = implemented)
## Batch 1 - foundation
- [x] config.py
- [x] src/utils/logging_utils.py, src/utils/io_utils.py
- [x] src/data/wesad_loader.py (discovery, loading, validation)
- [x] src/data/raw_csv.py (raw CSV upload schema)
- [x] src/data/synthetic.py (labelled synthetic data, tests/UI only)
## Batch 2 - signal processing and features
- [x] src/preprocessing/filters.py, windowing.py, pipeline.py
- [x] src/features/definitions.py, signal_features.py, extractor.py
## Batch 3 - evaluation and models
- [x] src/prediction/decision.py, risk.py, schema.py
- [x] src/evaluation/metrics.py, splits.py, thresholds.py
- [x] src/models/registry.py, trainer.py, artifacts.py
- [x] src/explainability/explain.py
- [x] train.py
## Batch 4 - prediction, reporting
- [x] src/prediction/predictor.py
- [x] src/reporting/history.py, pdf_report.py
## Batch 5 - application
- [x] src/ui/theme.py, components.py, state.py
- [x] app.py
- [x] app_pages/overview.py, signal_explorer.py, preprocessing.py, prediction.py,
      model_performance.py, explainability.py, reports.py, about.py
## Batch 6 - tests and docs
- [x] tests/*.py
- [x] requirements.txt, README.md, .gitignore, docs/*.md
