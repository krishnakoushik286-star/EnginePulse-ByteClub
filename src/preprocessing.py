import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Define dataset column names
columns = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Load NASA datasets
train = pd.read_csv(
    DATA_DIR / "train_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

test = pd.read_csv(
    DATA_DIR / "test_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

rul = pd.read_csv(
    DATA_DIR / "RUL_FD001.txt",
    sep=r"\s+",
    header=None,
    names=["RUL"]
)

# Calculate Remaining Useful Life
train["RUL"] = (
    train.groupby("engine_id")["cycle"].transform("max")
    - train["cycle"]
)

# Display dataset information
print("=" * 50)
print("ENGINEPULSE- AI PREDICTIVE MAINTENANCE")
print("=" * 50)

print("NASA Dataset Loaded Successfully!")
print("Training rows:", len(train))
print("Testing rows:", len(test))
print("Training engines:", train["engine_id"].nunique())
print("Testing engines:", test["engine_id"].nunique())
print("Sensor count: 21")
print("RUL labels:", len(rul))

print("\nSample Training Data:")
print(train[["engine_id", "cycle", "RUL"]].head(10))

# Save processed datasets
train.to_csv(DATA_DIR / "processed_train.csv", index=False)
test.to_csv(DATA_DIR / "processed_test.csv", index=False)

print("\nData preprocessing completed successfully!")