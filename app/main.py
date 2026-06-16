from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(
    title="BankMind API",
    version="1.0.0"
)

# Load model
model = joblib.load("models/random_forest_model.pkl")

# Input schema
class Customer(BaseModel):
    age: int
    job: int
    marital: int
    education: int
    default: int
    balance: int
    housing: int
    loan: int
    contact: int
    day: int
    month: int
    duration: int
    campaign: int
    pdays: int
    previous: int
    poutcome: int

@app.get("/")
def root():
    return {"message": "Welcome to BankMind API"}

@app.get("/health")
def health():
    return {"status": "ok", "model": "Random Forest"}

@app.post("/predict")
def predict(customer: Customer):
    df = pd.DataFrame([customer.model_dump()])

    prediction = model.predict(df)[0]
    probability = float(model.predict_proba(df)[0][1])

    return {
    "will_subscribe": bool(prediction),
    "probability": round(probability, 4),
    "top_factors": [
        "Account balance influences the prediction",
        "Previous campaign history is important",
        "Existing loan and housing status affect the decision"
    ]
}
    from pydantic import BaseModel

class ExplanationRequest(BaseModel):
    probability: float
    age: int
    balance: int
    housing: int
    loan: int

@app.post("/explain")
def explain(request: ExplanationRequest):
    if request.probability >= 0.5:
        explanation = (
            f"This customer has a high predicted subscription probability "
            f"({request.probability:.2%}). Their financial profile and past "
            f"characteristics suggest they may respond well to a targeted offer."
        )
    else:
        explanation = (
            f"This customer has a lower predicted subscription probability "
            f"({request.probability:.2%}). Additional engagement or a different "
            f"product strategy may be more effective."
        )

    return {
        "explanation": explanation
    }