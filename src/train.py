
from pathlib import Path
import json
import os

import pandas as pd
import numpy as np
import joblib
import mlflow

from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from features import FEATURES, NUM, CAT, ROOT


TRACKING = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")

mlflow.set_tracking_uri(TRACKING)
mlflow.set_experiment("Hostel_Food_Demand_Prediction")


def build_pipeline(model):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    prep = ColumnTransformer([
        ("num", numeric, NUM),
        ("cat", categorical, CAT)
    ])

    return Pipeline([
        ("preprocessor", prep),
        ("model", model)
    ])


def metrics(y, p):
    return {
        "MAE": float(mean_absolute_error(y, p)),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "R2": float(r2_score(y, p))
    }


def run_training():

    v1 = pd.read_csv(ROOT / "features/train_v1_features.csv")
    v2 = pd.read_csv(ROOT / "features/train_v2_features.csv")
    test = pd.read_csv(ROOT / "features/heldout_common_features.csv")

    candidates = [
        (
            "V1_Baseline_LinearRegression",
            v1,
            LinearRegression()
        ),
        (
            "V2_Updated_RandomForest",
            v2,
            RandomForestRegressor(
                n_estimators=180,
                max_depth=12,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        )
    ]

    results = []
    fitted = {}

    for name, train, est in candidates:

        # Split training data for validation
        tr, va = train_test_split(
            train,
            test_size=0.2,
            random_state=42
        )

        pipe = build_pipeline(est)
        pipe.fit(tr[FEATURES], tr["meals_required"])

        val = metrics(
            va["meals_required"],
            pipe.predict(va[FEATURES])
        )

        # Refit using all eligible training records
        pipe.fit(train[FEATURES], train["meals_required"])

        # Evaluate on common held-out data
        pred = np.maximum(
            0,
            pipe.predict(test[FEATURES])
        )

        overall = metrics(
            test["meals_required"],
            pred
        )

        regular = test["is_exam_period"] == 0
        exam = ~regular

        by_condition = {
            "regular": metrics(
                test.loc[regular, "meals_required"],
                pred[regular]
            ),
            "examination": metrics(
                test.loc[exam, "meals_required"],
                pred[exam]
            )
        }

        # MLflow experiment tracking and model registration
        with mlflow.start_run(run_name=name) as run:

            mlflow.log_param(
                "training_dataset",
                "V1" if "V1_" in name else "V2"
            )

            mlflow.log_param(
                "algorithm",
                est.__class__.__name__
            )

            mlflow.log_metrics({
                f"validation_{k}": v
                for k, v in val.items()
            })

            mlflow.log_metrics({
                f"heldout_{k}": v
                for k, v in overall.items()
            })

            mlflow.log_dict(
                by_condition,
                "heldout_by_condition.json"
            )

            signature = infer_signature(
                train[FEATURES],
                pipe.predict(train[FEATURES])
            )

            mlflow.sklearn.log_model(
                sk_model=pipe,
                artifact_path="model",
                registered_model_name="HostelMealDemandModel",
                signature=signature,
                input_example=train[FEATURES].head(2),
                skops_trusted_types=[
                    "numpy.dtype",
                    "sklearn.tree._tree.Tree"
                ]
            )

            results.append({
                "model": name,
                "validation": val,
                "heldout": overall,
                "by_condition": by_condition,
                "run_id": run.info.run_id
            })

        fitted[name] = pipe

    # Select production model using validation MAE
    selected = min(
        results,
        key=lambda r: r["validation"]["MAE"]
    )

    chosen = fitted[selected["model"]]

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "artifacts").mkdir(exist_ok=True)

    joblib.dump(
        chosen,
        ROOT / "models/production_model.joblib"
    )

    comparison = {
        "models": results,
        "selected_by_validation_MAE": selected["model"]
    }

    (ROOT / "artifacts/model_comparison.json").write_text(
        json.dumps(comparison, indent=2)
    )

    pd.DataFrame([
        {
            "model": r["model"],
            **{
                f"validation_{k}": v
                for k, v in r["validation"].items()
            },
            **{
                f"heldout_{k}": v
                for k, v in r["heldout"].items()
            }
        }
        for r in results
    ]).to_csv(
        ROOT / "artifacts/model_comparison.csv",
        index=False
    )

    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    run_training()
