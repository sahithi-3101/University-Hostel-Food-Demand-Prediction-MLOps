# University Hostel Food Demand Prediction — MLOps

## Problem
Predict meals required for an upcoming hostel meal service for about 1,500 students. Overproduction creates food waste; underproduction creates shortages.

## Workflow
Synthetic data (V1/V2) → common held-out split → reusable feature engineering → preprocessing/model pipelines → validation and held-out evaluation → MLflow registry → Prefect orchestration → GitHub Actions tests → FastAPI serving.

## Dataset versions
- V1: 250 regular academic-operation records.
- V2: V1 plus 100 examination-period records (350 total).
- Common holdout: 20 regular + 20 exam rows, excluded from both training datasets.
- Training V1: 230 regular rows. Training V2: 230 regular + 80 exam rows.

## Features
`attendance_ratio`, `previous_attendance_ratio`, `exam_attendance_effect`; raw categorical inputs are one-hot encoded and numeric inputs imputed/scaled in a scikit-learn Pipeline. Engineered CSVs are stored under `features/` and reused by training. API calls the same `engineer()` function.

## Run
```bash
pip install -r requirements.txt
python src/data_generation.py
python src/features.py
python src/train.py
```
Or run the complete orchestrated flow:
```bash
python src/workflow.py
```
Start API after training:
```bash
uvicorn app:app --reload
```
Health: `curl http://127.0.0.1:8000/health`
Prediction (regular):
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"day_of_week":"Monday","meal_type":"Lunch","total_students":1500,"expected_attendance":1250,"is_exam_period":0,"is_weekend":0,"previous_meal_attendance":1220,"weather":"Clear"}'
```
Exam prediction: same JSON with `is_exam_period` set to `1`.
Tests: `pytest -q`.

## Evaluation and model evolution
V1 baseline: Linear Regression trained only on regular training data. V2: Random Forest trained on V2 training data, which includes regular and exam conditions. Validation split is drawn only from training data. Both are evaluated on the exact same untouched 40-row holdout using MAE, RMSE, and R² overall and separately by condition. Lower MAE is the primary criterion. Production selection is made using validation MAE only; held-out metrics are reported only after selection. MLflow registers both logged models under `HostelMealDemandModel`.

## Important
Run generation → features → training before starting the API. MLflow local tracking database and `mlruns/` are created at runtime. Screenshots to capture: dataset version files, feature CSVs, MLflow experiment/registered versions, Prefect flow run, green GitHub Actions run, `/health`, and regular/exam `/predict` responses.
