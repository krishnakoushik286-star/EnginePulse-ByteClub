import pandas as pd
import numpy as np
import json

from pathlib import Path
from predict import predict_engines

ROOT = Path(__file__).resolve().parent.parent

print("=" * 50)
print("ENGINEPULSE - SENSOR ROBUSTNESS TEST")
print("=" * 50)

data = pd.read_csv(
    ROOT / "data" / "processed_test.csv"
)

sensor_columns = [
    "sensor_2", "sensor_3", "sensor_4",
    "sensor_7", "sensor_8", "sensor_9",
    "sensor_11", "sensor_12", "sensor_13",
    "sensor_14", "sensor_15", "sensor_17",
    "sensor_20", "sensor_21"
]

rng = np.random.default_rng(42)

# Test 1: Normal sensor data

normal, normal_time = predict_engines(data)

print("\nTEST 1: NORMAL SENSOR DATA")
print("Engines Processed:", len(normal))
print(f"Processing Time: {normal_time:.4f} seconds")


# Test 2: Missing sensor values

missing_data = data.copy()

for sensor in sensor_columns:

    mask = rng.random(len(missing_data)) < 0.10

    missing_data.loc[mask, sensor] = np.nan

missing, missing_time = predict_engines(missing_data)

print("\nTEST 2: 10% MISSING SENSOR VALUES")
print("Engines Processed:", len(missing))
print(f"Processing Time: {missing_time:.4f} seconds")


# Test 3: Noisy sensor values

noisy_data = data.copy()

for sensor in sensor_columns:

    scale = data[sensor].std() * 0.10

    noise = rng.normal(
        0,
        scale,
        len(noisy_data)
    )

    noisy_data[sensor] = (
        noisy_data[sensor] + noise
    )

noisy, noisy_time = predict_engines(noisy_data)

print("\nTEST 3: NOISY SENSOR VALUES")
print("Engines Processed:", len(noisy))
print(f"Processing Time: {noisy_time:.4f} seconds")


# Compare prediction stability

normal_rul = normal.set_index(
    "engine_id"
)["predicted_RUL"]

missing_rul = missing.set_index(
    "engine_id"
)["predicted_RUL"]

noisy_rul = noisy.set_index(
    "engine_id"
)["predicted_RUL"]

missing_change = float(
    (normal_rul - missing_rul).abs().mean()
)

noisy_change = float(
    (normal_rul - noisy_rul).abs().mean()
)

print("\nPREDICTION STABILITY")

print(
    f"Average RUL Change with Missing Data: "
    f"{missing_change:.2f} cycles"
)

print(
    f"Average RUL Change with Noisy Data: "
    f"{noisy_change:.2f} cycles"
)


# Compare accuracy against actual RUL

actual = pd.read_csv(
    ROOT / "data" / "predictions.csv"
).set_index("engine_id")["actual_RUL"]

def calculate_rmse(predictions):

    return float(np.sqrt(
        ((predictions - actual) ** 2).mean()
    ))

normal_rmse = calculate_rmse(normal_rul)
missing_rmse = calculate_rmse(missing_rul)
noisy_rmse = calculate_rmse(noisy_rul)

print("\nACCURACY UNDER SENSOR PROBLEMS")

print(f"Normal RMSE: {normal_rmse:.2f}")
print(f"Missing Data RMSE: {missing_rmse:.2f}")
print(f"Noisy Data RMSE: {noisy_rmse:.2f}")


# Save report

report = {
    "normal_engines": len(normal),
    "missing_data_engines": len(missing),
    "noisy_data_engines": len(noisy),
    "normal_processing_time": normal_time,
    "missing_processing_time": missing_time,
    "noisy_processing_time": noisy_time,
    "missing_data_rul_change": missing_change,
    "noisy_data_rul_change": noisy_change,
    "normal_rmse": normal_rmse,
    "missing_data_rmse": missing_rmse,
    "noisy_data_rmse": noisy_rmse
}

with open(
    ROOT / "models" / "robustness.json", "w"
) as file:

    json.dump(report, file, indent=4)

print("\nRobustness report saved successfully!")
print("=" * 50)