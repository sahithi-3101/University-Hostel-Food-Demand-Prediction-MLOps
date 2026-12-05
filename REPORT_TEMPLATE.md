# MLOps Implementation Report
## University Hostel Food Demand Prediction

### 1. Problem statement and objectives
The hostel serves approximately 1,500 students. This system estimates meals required for the next service to reduce food waste and prevent shortages. The objective is to implement data versioning, reusable preprocessing/features, model evolution, experiment/model registration, workflow automation, CI testing and API serving.

### 2. Architecture
```text
Synthetic data generator
      ↓
V1 regular (250) → V2 (+100 exam)
      ↓
Common holdout reservation (20 regular + 20 exam)
      ↓
Preprocessing + feature engineering + feature CSV store
      ↓
V1 Linear Regression baseline / V2 Random Forest retraining
      ↓
Validation selection + common held-out evaluation
      ↓
MLflow experiment tracking + model registry
      ↓
Prefect orchestration + GitHub Actions tests
      ↓
FastAPI /health and /predict
```

### 3. Data design and versioning
Inputs: day, meal type, total students, expected attendance, exam flag, weekend flag, previous attendance and weather. Target: meals_required. V1 contains 250 regular records. V2 contains all V1 records plus 100 exam records with meal-specific attendance shifts. A common 40-record holdout (20 per condition) is reserved before fitting. V1 training uses 230 regular rows; V2 training uses 230 regular plus 80 exam rows.

### 4. Pipeline and feature store
Missing numeric values are median-imputed, categorical values mode-imputed, categorical values one-hot encoded and numeric values standardized. Engineered features: attendance_ratio, previous_attendance_ratio and exam_attendance_effect. Feature CSVs are saved separately and reused by training. Inference uses the same feature engineering function and fitted preprocessing pipeline.

### 5. Model training and evaluation
V1 baseline: Linear Regression. V2 retraining: Random Forest Regressor (180 trees, max depth 12, minimum leaf size 2). A validation split from training data is used for model selection. The same untouched holdout is used for final comparison. Primary metric is MAE (lower is better); RMSE and R² are also reported. Results are generated in `artifacts/model_comparison.csv` and JSON. Model selection is based on validation MAE, never held-out MAE.

### 6. MLflow registry and model evolution
Both models are logged to the `Hostel_Food_Demand_Prediction` experiment and registered under `HostelMealDemandModel`. The V1 baseline and V2 updated model form two registry versions. The selected model is exported to `models/production_model.joblib` for serving. Attach screenshots of MLflow runs and registered versions.

### 7. Prefect, CI/CD and serving
Prefect flow orchestrates data generation, feature creation and training/registration. GitHub Actions installs dependencies and runs pytest for health and input validation. FastAPI exposes `/health` and `/predict`. Predictions are clipped to a non-negative integer. Attach green Actions run and API responses for both regular and exam inputs.

### 8. Results and screenshots
Paste the actual generated metrics table from `artifacts/model_comparison.csv`. Do not fabricate metrics. Attach screenshots of: V1/V2 dataset counts, version log, feature files, Prefect flow completion, MLflow registered versions, GitHub Actions success, `/health`, regular prediction and exam prediction.

### 9. Conclusion
The implementation demonstrates an end-to-end MLOps lifecycle for hostel meal demand. Dataset evolution adds examination behaviour, reusable features support consistent training/inference, MLflow tracks/registers model versions, Prefect orchestrates the workflow, GitHub Actions validates code and FastAPI serves predictions.
