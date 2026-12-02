import csv
import tempfile
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


EXPERIMENT_NAME = "Churn_Modelling"


def prepare_data(csv_path="Churn_Modelling.csv"):
    """Charge le CSV, prépare les variables et sépare les données."""
    df = pd.read_csv(csv_path)

    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    X = df.drop(columns=["Exited", "Surname", "Geography", "RowNumber", "CustomerId"])
    y = df["Exited"]

    return train_test_split(X, y, test_size=0.2, random_state=1)


def train_model(X_train, y_train):
    """Entraîne le modèle et enregistre ses paramètres et le modèle dans MLflow."""
    mlflow.set_experiment(EXPERIMENT_NAME)

    model = RandomForestClassifier(n_estimators=100, random_state=42)

    with mlflow.start_run(run_name="train_random_forest"):
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("random_state", 42)

        model.fit(X_train, y_train)

        mlflow.sklearn.log_model(
            sk_model=model,
            name="random_forest_model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

    return model


def evaluate_model(model, X_test, y_test):
    """Calcule et enregistre l'accuracy, le F1-score et la matrice de confusion."""
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions)

    print(f"Accuracy : {accuracy * 100:.2f} %")
    print(f"F1-score : {f1:.4f}")
    print("Matrice de confusion :")
    print(matrix)

    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="evaluate_random_forest"):
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_score", f1)

        with tempfile.TemporaryDirectory() as temp_dir:
            artifact_path = Path(temp_dir) / "confusion_matrix.csv"

            with artifact_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerows(matrix.tolist())

            mlflow.log_artifact(
                str(artifact_path),
                artifact_path="evaluation",
            )

    return accuracy, matrix


def save_model(model, model_path="classifier.joblib"):
    """Enregistre le modèle entraîné dans un fichier."""
    joblib.dump(model, model_path)
    print(f"Modèle enregistré dans : {model_path}")


def load_model(model_path="classifier.joblib"):
    """Charge un modèle enregistré."""
    return joblib.load(model_path)


def predict(model, data):
    """Produit des prédictions avec le modèle."""
    return model.predict(data)
