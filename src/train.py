import pandas as pd
import numpy as np
import joblib
import time

from pathlib import Path
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Project folders
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"

MODELS.mkdir(exist_ok=True)

print("=" * 55)
print("ENGINEPULSE - AI MODEL TRAINING")
print("=" * 55)

# Load processed datasets
train = pd.read_csv(DATA / "processed_train.csv")
test = pd.read_csv(DATA / "processed_test.csv")

actual_rul = pd.read_csv(
    DATA / "RUL_FD001.txt",
    sep=r"\s+",
    header=None
).iloc[:, 0].to_numpy()

# Select useful sensors
sensors = [
    "sensor_2", "sensor_3", "sensor_4",
    "sensor_7", "sensor_8", "sensor_9",
    "sensor_11", "sensor_12", "sensor_13",
    "sensor_14", "sensor_15", "sensor_17",
    "sensor_20", "sensor_21"
]

# Handle missing values and smooth sensor noise
medians = train[sensors].median()

def prepare_features(df):
    df = df.sort_values(
        ["engine_id", "cycle"]
    ).copy()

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

train = prepare_features(train)
test = prepare_features(test)

features = (
    ["cycle"] + sensors
    + [s + "_avg" for s in sensors]
)

X_train = train[features]
y_train = train["RUL"].clip(upper=125)

# Create AI model
model = LGBMRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=7,
    num_leaves=31,
    random_state=42,
    n_jobs=4,
    verbosity=-1
)

print("\nTraining AI model...")

start = time.perf_counter()

model.fit(X_train, y_train)

training_time = time.perf_counter() - start

print("Model trained successfully!")

# Test on the latest cycle of each engine
last_cycles = (
    test.groupby("engine_id")
    .tail(1)
    .sort_values("engine_id")
)

X_test = last_cycles[features]

start = time.perf_counter()

predictions = np.maximum(
    model.predict(X_test), 0
)

inference_time = time.perf_counter() - start

# Calculate evaluation metrics
rmse = np.sqrt(
    mean_squared_error(actual_rul, predictions)
)

mae = mean_absolute_error(
    actual_rul, predictions
)

# NASA scoring function
errors = predictions - actual_rul

nasa_score = np.sum(
    np.where(
        errors < 0,
        np.expm1(-errors / 13),
        np.expm1(errors / 10)
    )
)

# Simple baseline comparison
baseline = np.maximum(
    train.groupby("engine_id")["cycle"]
    .max().median()
    - last_cycles["cycle"].to_numpy(),
    0
)

baseline_rmse = np.sqrt(
    mean_squared_error(actual_rul, baseline)
)

# Save trained model and preprocessing information
joblib.dump(
    {
        "model": model,
        "features": features,
        "sensors": sensors,
        "medians": medians
    },
    MODELS / "ENGINEPULSE_model.pkl"
)

# Save predictions
results = pd.DataFrame({
    "engine_id": last_cycles["engine_id"].to_numpy(),
    "actual_RUL": actual_rul,
    "predicted_RUL": predictions.round(2)
})

results.to_csv(
    DATA / "predictions.csv",
    index=False
)

# Display results
print("\n" + "=" * 55)
print("ENGINEPULSE - MODEL PERFORMANCE")
print("=" * 55)

print(f"RMSE: {rmse:.2f} cycles")
print(f"MAE: {mae:.2f} cycles")
print(f"NASA Score: {nasa_score:.2f}")
print(f"Baseline RMSE: {baseline_rmse:.2f}")
print(f"Training Time: {training_time:.2f} seconds")
print(f"Inference Time: {inference_time:.4f} seconds")
print(f"Engines Tested: {len(predictions)}")

print("\nSample Predictions:")
print(results.head(10).to_string(index=False))

print("\nModel saved: models/ENGINEPULSE_model.pkl")
print("Predictions saved: data/predictions.csv")
print("\nENGINEPULSE MODEL TRAINING COMPLETED!")