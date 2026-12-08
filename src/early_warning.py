import pandas as pd
import numpy as np
import json
import joblib

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

print("=" * 55)
print("ENGINEPULSE - HISTORICAL EARLY WARNING TEST")
print("=" * 55)

# Load trained AI model
bundle = joblib.load(
    ROOT / "models" / "ENGINEPULSE_model.pkl"
)

model = bundle["model"]
features = bundle["features"]
sensors = bundle["sensors"]
medians = bundle["medians"]

# Load historical test data
data = pd.read_csv(
    ROOT / "data" / "processed_test.csv"
)

actual = pd.read_csv(
    ROOT / "data" / "predictions.csv"
)

data = data.sort_values(
    ["engine_id", "cycle"]
).copy()

# Prepare sensor features
data[sensors] = (
    data.groupby("engine_id")[sensors].ffill()
)

data[sensors] = data[sensors].fillna(medians)

for sensor in sensors:

    data[sensor + "_avg"] = (
        data.groupby("engine_id")[sensor]
        .transform(
            lambda x: x.rolling(
                5, min_periods=1
            ).mean()
        )
    )

# Predict RUL for every recorded cycle
data["predicted_RUL"] = np.maximum(
    model.predict(data[features]), 0
)

# Calculate true remaining life
last_cycles = data.groupby(
    "engine_id"
)["cycle"].max()

actual_rul = actual.set_index(
    "engine_id"
)["actual_RUL"]

failure_cycles = last_cycles + actual_rul

data["actual_RUL"] = (
    data["engine_id"].map(failure_cycles)
    - data["cycle"]
)

# Warning configuration
warning_threshold = 50
minimum_lead_time = 5

results = []

for engine, history in data.groupby("engine_id"):

    # Evaluate only engines observed in the risk window
    risk_window = history[
        (history["actual_RUL"] <= warning_threshold)
        & (history["actual_RUL"] >= minimum_lead_time)
    ]

    if risk_window.empty:
        continue

    alerts = risk_window[
        risk_window["predicted_RUL"] <= warning_threshold
    ]

    detected = not alerts.empty

    lead_time = (
        float(alerts.iloc[0]["actual_RUL"])
        if detected else None
    )

    results.append({
        "engine_id": int(engine),
        "detected": detected,
        "warning_lead_cycles": lead_time
    })

report_df = pd.DataFrame(results)

eligible = len(report_df)

detected_count = (
    int(report_df["detected"].sum())
    if eligible > 0 else 0
)

missed = eligible - detected_count

detection_rate = (
    detected_count / eligible * 100
    if eligible > 0 else 0
)

average_lead = (
    float(report_df["warning_lead_cycles"].mean())
    if detected_count > 0 else 0
)

report = {
    "total_test_engines": int(
        data["engine_id"].nunique()
    ),
    "eligible_engines": eligible,
    "detected_engines": detected_count,
    "missed_engines": missed,
    "historical_detection_rate": round(
        detection_rate, 2
    ),
    "average_warning_lead_cycles": round(
        average_lead, 2
    ),
    "warning_threshold": warning_threshold,
    "minimum_lead_time": minimum_lead_time
}

with open(
    ROOT / "models" / "early_warning.json", "w"
) as file:

    json.dump(report, file, indent=4)

report_df.to_csv(
    ROOT / "data" / "early_warning_report.csv",
    index=False
)

print("\nHISTORICAL EARLY WARNING RESULTS")

print("Total Test Engines:", report["total_test_engines"])
print("Eligible Engines:", eligible)
print("Successfully Detected:", detected_count)
print("Missed Engines:", missed)

print(
    f"Historical Detection Rate: "
    f"{detection_rate:.2f}%"
)

print(
    f"Average Warning Lead Time: "
    f"{average_lead:.2f} cycles"
)

print("\nEarly warning report saved successfully!")
print("=" * 55)