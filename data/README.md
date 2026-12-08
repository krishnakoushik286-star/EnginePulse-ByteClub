# EnginePulse Dataset Documentation

## Dataset Name

NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset — FD001.

## Dataset Source

NASA Prognostics Center of Excellence (PCoE).

Official source:
https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository

## Dataset Description

The dataset contains simulated turbofan engine degradation data used to predict Remaining Useful Life (RUL).

- Training engines: 100
- Testing engines: 100
- Training records: 20,631
- Testing records: 13,096
- Operational settings: 3
- Sensor measurements: 21

## Required Files

Download and extract the dataset. Place the following files inside the data folder:

- train_FD001.txt
- test_FD001.txt
- RUL_FD001.txt

## Data Preprocessing

Run the following command from the project root:

```bash
python src/preprocessing.py
```

This generates:

- processed_train.csv
- processed_test.csv

## Data Usage and Licensing

The dataset is used for educational research and hackathon purposes.

Original dataset ownership and attribution remain with NASA and the respective contributors. Refer to the official source for applicable usage and redistribution terms.

Raw and processed datasets are excluded from this repository as a precaution until redistribution permissions are verified.

## Application

EnginePulse uses this dataset for:

- Remaining Useful Life prediction
- Engine health monitoring
- Early-warning detection
- Maintenance recommendations
- Model performance evaluation
- Sensor robustness testing