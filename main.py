import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.preprocessing import split_data
from src.evaluate import evaluate_model
from src.config import EXPERIMENT_NAME, RANDOM_STATE
from src.config import TARGET_COLUMN


def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}")
    return pd.read_csv(path)


def main():

    # ---------------------------
    # Setup MLflow Experiment
    # ---------------------------
    mlflow.set_experiment(EXPERIMENT_NAME)

    # ---------------------------
    # Load Dataset
    # ---------------------------
    data_path = "data/dataset.csv"
    df = load_data(data_path)
    print(df.columns)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset.")

    X_train, X_test, y_train, y_test = split_data(df)

    # ---------------------------
    # Hyperparameter Grid
    # ---------------------------
    param_grid = [
        {"n_estimators": 100, "max_depth": 5},
        {"n_estimators": 200, "max_depth": 8},
        {"n_estimators": 300, "max_depth": 10},
    ]

    best_accuracy = 0.0
    best_model = None
    best_params = None

    # ---------------------------
    # Training Loop
    # ---------------------------
    for params in param_grid:

        with mlflow.start_run():

            # Merge params with fixed random_state
            model_params = {
                **params,
                "random_state": RANDOM_STATE,
                "n_jobs": -1
            }

            # Train model
            model = RandomForestClassifier(**model_params)
            model.fit(X_train, y_train)

            # Evaluate
            metrics = evaluate_model(model, X_test, y_test)

            # ---------------------------
            # Log to MLflow
            # ---------------------------
            mlflow.log_params(model_params)
            mlflow.log_metrics(metrics)

            mlflow.sklearn.log_model(
                model,
                name="model"
            )

            # ---------------------------
            # Track Best Model
            # ---------------------------
            if metrics["accuracy"] > best_accuracy:
                best_accuracy = metrics["accuracy"]
                best_model = model
                best_params = model_params

            print(f"Run completed with params: {model_params}")
            print(f"Metrics: {metrics}")
            print("-" * 50)

    # ---------------------------
    # Save Best Model Locally
    # ---------------------------
    os.makedirs("models", exist_ok=True)

    best_model_path = "models/best_model.pkl"
    joblib.dump(best_model, best_model_path)

    print("\n==============================")
    print("Training Finished")
    print(f"Best Accuracy: {best_accuracy}")
    print(f"Best Params: {best_params}")
    print(f"Best Model Saved At: {best_model_path}")
    print("==============================\n")


if __name__ == "__main__":
    main()
