import pandas as pd
import numpy as np
import json

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

print("=" * 50)
print("ENGINEPULSE - MODEL EVALUATION")
print("=" * 50)

df = pd.read_csv(
    ROOT / "data" / "predictions.csv"
)

actual = df["actual_RUL"]
predicted = df["predicted_RUL"]

errors = predicted - actual

# Model performance
rmse = float(np.sqrt(np.mean(errors ** 2)))

mae = float(np.mean(np.abs(errors)))

nasa_score = float(np.sum(
    np.where(
        errors < 0,
        np.expm1(-errors / 13),
        np.expm1(errors / 10)
    )
))

# Early warning evaluation
threshold = 50

actual_risk = actual <= threshold
predicted_risk = predicted <= threshold

tp = int((actual_risk & predicted_risk).sum())

tn = int((~actual_risk & ~predicted_risk).sum())

fp = int((~actual_risk & predicted_risk).sum())

fn = int((actual_risk & ~predicted_risk).sum())

recall = (
    tp / (tp + fn) * 100
    if tp + fn > 0 else 0
)

precision = (
    tp / (tp + fp) * 100
    if tp + fp > 0 else 0
)

accuracy = (
    (tp + tn) / len(df) * 100
)

# Baseline comparison
train = pd.read_csv(
    ROOT / "data" / "processed_train.csv"
)

test = pd.read_csv(
    ROOT / "data" / "processed_test.csv"
)

median_life = train.groupby(
    "engine_id"
)["cycle"].max().median()

latest = test.groupby(
    "engine_id"
)["cycle"].max()

baseline = (
    median_life - df["engine_id"].map(latest)
).clip(lower=0)

baseline_rmse = float(np.sqrt(
    np.mean((baseline - actual) ** 2)
))

improvement = (
    (baseline_rmse - rmse)
    / baseline_rmse * 100
    if baseline_rmse > 0 else 0
)

# Save evaluation report
report = {
    "engines_tested": len(df),
    "rmse": round(rmse, 2),
    "mae": round(mae, 2),
    "nasa_score": round(nasa_score, 2),
    "warning_threshold_cycles": threshold,
    "actual_at_risk_engines": tp + fn,
    "correctly_detected": tp,
    "missed_at_risk_engines": fn,
    "false_alerts": fp,
    "true_negatives": tn,
    "at_risk_detection_rate": round(recall, 2),
    "alert_precision": round(precision, 2),
    "classification_accuracy": round(accuracy, 2),
    "baseline_rmse": round(baseline_rmse, 2),
    "rmse_improvement_percent": round(improvement, 2)
}

with open(
    ROOT / "models" / "evaluation.json", "w"
) as file:

    json.dump(report, file, indent=4)

print("\nMODEL PERFORMANCE")

print(f"Engines Tested: {len(df)}")
print(f"RMSE: {rmse:.2f} cycles")
print(f"MAE: {mae:.2f} cycles")
print(f"NASA Score: {nasa_score:.2f}")

print("\nEARLY WARNING EVALUATION")

print(f"Actual At-Risk Engines: {tp + fn}")
print(f"Correctly Detected: {tp}")
print(f"Missed At-Risk Engines: {fn}")
print(f"False Alerts: {fp}")

print(f"At-Risk Detection Rate: {recall:.2f}%")
print(f"Alert Precision: {precision:.2f}%")
print(f"Classification Accuracy: {accuracy:.2f}%")

print("\nBASELINE COMPARISON")

print(f"Baseline RMSE: {baseline_rmse:.2f}")
print(f"EnginePulse RMSE: {rmse:.2f}")
print(f"RMSE Improvement: {improvement:.2f}%")

print("\nEvaluation report saved successfully!")

print("=" * 50)