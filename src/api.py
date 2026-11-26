from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import joblib


# ============================================================
# 1. CREATE FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Agricultural Yield Prediction API",
    description="ML API for predicting agricultural crop yield",
    version="1.0.0"
)

# ============================================================
# CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# 2. LOAD TRAINED MODEL
# ============================================================

model = joblib.load(
    "models/agricultural_yield_model.pkl"
)

feature_names = joblib.load(
    "models/feature_names.pkl"
)


# ============================================================
# 3. INPUT DATA MODEL
# ============================================================

class PredictionRequest(BaseModel):

    crop: str
    crop_year: int
    season: str
    state: str
    area: float
    annual_rainfall: float
    fertilizer: float
    pesticide: float


# ============================================================
# 4. ROOT ENDPOINT
# ============================================================

@app.get("/")
def root():

    return {
        "message": "Agricultural Yield Prediction API",
        "status": "running"
    }


# ============================================================
# 5. HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


# ============================================================
# 6. PREDICTION ENDPOINT
# ============================================================

@app.post("/predict")
def predict(request: PredictionRequest):

    try:

        # ----------------------------------------------------
        # Convert request to DataFrame
        # ----------------------------------------------------

        input_data = pd.DataFrame([
            {
                "Crop": request.crop,
                "Crop_Year": request.crop_year,
                "Season": request.season,
                "State": request.state,
                "Area": request.area,
                "Annual_Rainfall": request.annual_rainfall,
                "Fertilizer": request.fertilizer,
                "Pesticide": request.pesticide
            }
        ])


        # ----------------------------------------------------
        # Clean categorical values
        # ----------------------------------------------------

        input_data["Crop"] = (
            input_data["Crop"]
            .astype(str)
            .str.strip()
        )

        input_data["Season"] = (
            input_data["Season"]
            .astype(str)
            .str.strip()
        )

        input_data["State"] = (
            input_data["State"]
            .astype(str)
            .str.strip()
        )


        # ----------------------------------------------------
        # One-hot encoding
        # ----------------------------------------------------

        input_data = pd.get_dummies(
            input_data,
            columns=["Crop", "Season", "State"],
            drop_first=True
        )


        # ----------------------------------------------------
        # Make sure input has exactly the same features
        # ----------------------------------------------------

        input_data = input_data.reindex(
            columns=feature_names,
            fill_value=0
        )


        # ----------------------------------------------------
        # Make prediction
        # ----------------------------------------------------

        prediction = model.predict(input_data)[0]


        # ----------------------------------------------------
        # Return response
        # ----------------------------------------------------

        return {
            "predicted_yield": round(
                float(prediction),
                4
            ),
            "unit": "yield units as defined by dataset"
        }


    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )