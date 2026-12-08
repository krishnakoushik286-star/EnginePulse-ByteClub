import pandas as pd
import numpy as np
import json

from pathlib import Path
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent.parent

print("ENGINEPULSE - PREDICTION CONFIDENCE")

train = pd.read_csv(
    ROOT / "data" / "processed_train.csv"
)

sensors = [
    "sensor_2", "sensor_3", "sensor_4",
    "sensor_7", "sensor_8", "sensor_9",
    "sensor_11", "sensor_12", "sensor_13",
    "sensor_14", "sensor_15", "sensor_17",
    "sensor_20", "sensor_21"
]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

fit_idx, val_idx = next(
    splitter.split(train, groups=train["engine_id"])
)

fit_data = train.iloc[fit_idx].copy()
val_data = train.iloc[val_idx].copy()

medians = fit_data[sensors].median()

def prepare(df):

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

fit_data = prepare(fit_data)
val_data = prepare(val_data)

features = (
    ["cycle"] + sensors
    + [s + "_avg" for s in sensors]
)

model = LGBMRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=7,
    num_leaves=31,
    random_state=42,
    n_jobs=4,
    verbosity=-1
)

print("Training validation model...")

model.fit(
    fit_data[features],
    fit_data["RUL"].clip(upper=125)
)

predictions = np.maximum(
    model.predict(val_data[features]), 0
)

errors = np.abs(
    val_data["RUL"].to_numpy() - predictions
)

margin = float(np.quantile(errors, 0.90))

report = {
    "error_margin": round(margin, 2),
    "validation_percentile": 90,
    "validation_engines": int(
        val_data["engine_id"].nunique()
    ),
    "validation_mae": round(float(errors.mean()), 2)
}

with open(
    ROOT / "models" / "confidence.json", "w"
) as file:

    json.dump(report, file, indent=4)

print("\nCONFIDENCE ANALYSIS COMPLETED")
print("Validation Engines:", report["validation_engines"])
print("Average Error:", report["validation_mae"])
print("Estimated Error Margin:", report["error_margin"])
print("Confidence report saved successfully!")