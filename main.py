# ============================================
# AGRICULTURE CROP YIELD PREDICTION
# FASTAPI + RANDOM FOREST REGRESSION
# ============================================

from fastapi import FastAPI, HTTPException
from pathlib import Path

import pandas as pd
import numpy as np

from typing import Any

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================
# 1. CREATE FASTAPI APPLICATION
# ============================================

app = FastAPI(
    title="Agriculture Crop Yield Prediction API",
    description="Predict crop yield using Machine Learning",
    version="1.0"
)


# ============================================
# 2. LOAD DATASET
# ============================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "agriculture.csv"

TARGET = "Crop_Yield_t_ha"

try:
    df = pd.read_csv(DATA_PATH)

except FileNotFoundError:
    raise RuntimeError(
        "agriculture.csv not found. "
        "Keep it in the same folder as main.py."
    )


# ============================================
# 3. DATA PREPARATION
# ============================================

# Remove rows where target is missing

df = df.dropna(subset=[TARGET])

# Separate features and target

X = df.drop(columns=[TARGET])

y = df[TARGET]

# Identify numerical columns

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

# Identify categorical columns

categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()


# ============================================
# 4. HANDLE MISSING VALUES
# ============================================

numeric_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]
)


categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)


# ============================================
# 5. COLUMN TRANSFORMER
# ============================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numeric_transformer,
            numeric_features
        ),
        (
            "cat",
            categorical_transformer,
            categorical_features
        )
    ]
)


# ============================================
# 6. RANDOM FOREST MODEL
# ============================================

model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)


# ============================================
# 7. TRAIN TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ============================================
# 8. MODEL TRAINING
# ============================================

model.fit(X_train, y_train)


# ============================================
# 9. MODEL EVALUATION
# ============================================

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)


# ============================================
# 10. STORE FEATURE NAMES
# ============================================

feature_names = X.columns.tolist()


# ============================================
# 11. HOME ENDPOINT
# ============================================

@app.get("/")
def home():

    return {
        "message": "Agriculture Crop Yield Prediction API",
        "status": "Running successfully",
        "algorithm": "Random Forest Regression"
    }


# ============================================
# 12. ABOUT ENDPOINT
# ============================================

@app.get("/about")
def about():

    return {
        "project": "Agriculture Crop Yield Prediction",
        "algorithm": "Random Forest Regression",
        "dataset_rows": len(df),
        "input_features": len(feature_names),
        "target_column": TARGET
    }


# ============================================
# 13. MODEL PERFORMANCE ENDPOINT
# ============================================

@app.get("/model-performance")
def model_performance():

    return {
        "algorithm": "Random Forest Regression",

        "evaluation_metrics": {
            "MAE": round(float(mae), 4),
            "MSE": round(float(mse), 4),
            "RMSE": round(float(rmse), 4),
            "R2_Score": round(float(r2), 4)
        },

        "training_samples": len(X_train),

        "testing_samples": len(X_test)
    }


# ============================================
# 14. PREDICTION ENDPOINT
# ============================================

@app.post("/predict")
def predict(data: dict[str, Any]):

    try:

        # Check missing feature names

        missing_features = [
            feature
            for feature in feature_names
            if feature not in data
        ]

        if missing_features:

            raise HTTPException(
                status_code=400,
                detail={
                    "message": "Missing required features",
                    "missing_features": missing_features
                }
            )

        # Create DataFrame

        input_df = pd.DataFrame(
            [data],
            columns=feature_names
        )

        # Convert numerical inputs

        for col in numeric_features:

            input_df[col] = pd.to_numeric(
                input_df[col],
                errors="raise"
            )

        # Make prediction

        prediction = model.predict(input_df)[0]

        return {
            "message": "Prediction successful",

            "predicted_crop_yield_t_ha": round(
                float(prediction), 3
            ),

            "unit": "tonnes per hectare"
        }

    except HTTPException:
        raise

    except (ValueError, TypeError) as e:

        raise HTTPException(
            status_code=400,
            detail=f"Invalid input: {str(e)}"
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


# ============================================
# 15. DATASET INFORMATION ENDPOINT
# ============================================

@app.get("/dataset-info")
def dataset_info():

    return {
        "dataset_name": "Agriculture Dataset",
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "input_features": len(feature_names),
        "target_column": TARGET,
        "features": feature_names
    }