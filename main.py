from pathlib import Path
from typing import Union
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
artifact = joblib.load(BASE_DIR / "best_laptop_models.joblib")

clf_pipeline = artifact["clf_pipeline"]
reg_pipeline = artifact["reg_pipeline"]
FEATURE_NAMES = artifact["feature_names"]
NUMERIC_FEATURES = set(artifact["numeric_features"])
TARGET_NAMES = {int(k): v for k, v in artifact["target_names"].items()}

app = FastAPI(
    title="Laptop Price & Tier Prediction API",
    description="Predicts both the laptop price (Regression) and price tier (Classification).",
    version="1.0.0"
)

class PredictionInput(BaseModel):
    features: dict[str, Union[float, int, str]]

@app.get("/")
def home():
    return {
        "message": "Laptop Price & Tier API is running",
        "best_classification_model": artifact["best_clf_name"],
        "best_regression_model": artifact["best_reg_name"],
        "docs": "/docs",
        "prediction_endpoint": "/predict"
    }

@app.post("/predict")
def predict(payload: PredictionInput):
    received = payload.features
    missing = [name for name in FEATURE_NAMES if name not in received]
    extra = [name for name in received if name not in FEATURE_NAMES]

    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Input features do not match the model requirements",
                "missing_features": missing,
                "unexpected_features": extra
            }
        )

    cleaned_row = {}
    for name in FEATURE_NAMES:
        val = received[name]
        if name in NUMERIC_FEATURES:
            try:
                cleaned_row[name] = float(val)
            except (ValueError, TypeError):
                raise HTTPException(
                    status_code=422,
                    detail=f"Feature '{name}' must be a valid number"
                )
        else:
            cleaned_row[name] = str(val)

    try:
        input_df = pd.DataFrame([[cleaned_row[name] for name in FEATURE_NAMES]], columns=FEATURE_NAMES)

        predicted_price = float(reg_pipeline.predict(input_df)[0])
        class_id = int(clf_pipeline.predict(input_df)[0])

        response = {
            "predicted_price": round(predicted_price, 2),
            "price_tier": TARGET_NAMES[class_id],
            "class_id": class_id
        }

        if hasattr(clf_pipeline, "predict_proba"):
            probs = clf_pipeline.predict_proba(input_df)[0]
            response["probabilities"] = {
                TARGET_NAMES[int(cid)]: round(float(p), 4)
                for cid, p in zip(clf_pipeline.classes_, probs)
            }

        return response
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction failed") from exc
