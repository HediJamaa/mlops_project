import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from model_pipeline import load_model, predict

app = FastAPI()

# Charger le modèle sauvegardé
model = load_model("classifier.joblib")


class ChurnInput(BaseModel):
    CreditScore: int
    Gender: int
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


@app.post("/predict")
def predict_churn(data: ChurnInput):
    features = pd.DataFrame(
        [data.model_dump()],
        columns=[
            "CreditScore",
            "Gender",
            "Age",
            "Tenure",
            "Balance",
            "NumOfProducts",
            "HasCrCard",
            "IsActiveMember",
            "EstimatedSalary",
        ],
    )

    result = predict(model, features)
    prediction = int(result[0])

    if prediction == 1:
        decision = "Le client va quitter la banque."
    else:
        decision = "Le client va rester à la banque."

    return {
        "prediction": prediction,
        "decision": decision,
    }
