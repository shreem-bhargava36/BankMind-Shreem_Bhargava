# BankMind - AI-Driven Cross-Sell Recommendation System

## Overview
This project predicts whether a bank customer is likely to subscribe to a term deposit using machine learning.

## Tech Stack
- Python
- Pandas
- Scikit-learn
- FastAPI
- Joblib

## ML Models
- Logistic Regression
- Random Forest (selected model)

## Run the project

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python notebooks/train_model.py
```

Run the API:

```bash
uvicorn app.main:app --reload
```

Open documentation:

```
http://127.0.0.1:8000/docs
```

## Endpoints

- `GET /`
- `GET /health`
- `POST /predict`

The `/predict` endpoint returns:
- subscription prediction
- probability
- top contributing factors