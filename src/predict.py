import pandas as pd
import numpy as np
import joblib
import time

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"

# Load trained AI model
bundle = joblib.load(
    MODELS / "ENGINEPULSE_model.pkl"
)

model = bundle["model"]
features = bundle["features"]
sensors = bundle["sensors"]
medians = bundle["medians"]


# Prepare incoming sensor data
def prepare_features(df):

    df = df.sort_values(
        ["engine_id", "cycle"]
    ).copy()

    df[sensors] = df[sensors].apply(
        pd.to_numeric, errors="coerce"
    )

    df[sensors] = df[sensors].replace(
        [np.inf, -np.inf], np.nan
    )

    df[sensors] = (
        df.groupby("engine_id")[sensors].ffill()
    )

    df[sensors] = df[sensors].fillna(medians)

    for sensor in sensors:

        df[sensor + "_avg"] = (
            df.groupby("engine_id")[sensor]
            .transform(
                lambda x: x.rolling(
                    5, min_periods=1
                ).mean()
            )
        )

    return df


# Generate risk status
def get_status(rul):

    if rul <= 20:
        return "Critical"

    elif rul <= 50:
        return "Warning"

    return "Healthy"


# Generate fresh AI predictions
def predict_engines(sensor_data):

    start = time.perf_counter()

    processed = prepare_features(sensor_data)

    latest = (
        processed.groupby("engine_id")
        .tail(1)
        .sort_values("engine_id")
    )

    predictions = np.maximum(
        model.predict(latest[features]), 0
    )

    results = pd.DataFrame({

        "engine_id": latest["engine_id"].to_numpy(),

        "current_cycle": latest["cycle"].to_numpy(),

        "predicted_RUL": predictions.round(2)

    })

    # Estimated health index
    results["Health"] = (
        results["predicted_RUL"] / 125 * 100
    ).clip(0, 100).round(2)

    results["Status"] = (
        results["predicted_RUL"].apply(get_status)
    )

    # Suggested maintenance timing
    results["Service_within_cycles"] = (
        results["predicted_RUL"] - 20
    ).clip(lower=0).astype(int)

    elapsed = time.perf_counter() - start

    return results, elapsed


# Test prediction engine
if __name__ == "__main__":

    print("=" * 55)
    print("ENGINEPULSE - LIVE AI PREDICTION")
    print("=" * 55)

    sensor_data = pd.read_csv(
        DATA / "processed_test.csv"
    )

    results, elapsed = predict_engines(sensor_data)

    print("\nAI Prediction Successful!")

    print("Total Engines:", len(results))

    print(
        "Healthy Engines:",
        (results["Status"] == "Healthy").sum()
    )

    print(
        "Warning Engines:",
        (results["Status"] == "Warning").sum()
    )

    print(
        "Critical Engines:",
        (results["Status"] == "Critical").sum()
    )

    print(f"Processing Time: {elapsed:.4f} seconds")

    print("\nSample Live Predictions:")

    print(
        results.head(10).to_string(index=False)
    )

    results.to_csv(
        DATA / "live_predictions.csv",
        index=False
    )

    print("\nLive predictions saved successfully!")

    print("ENGINEPULSE PREDICTION ENGINE READY!")