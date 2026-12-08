# EnginePulse
### Intelligence Before Failure

AI-Powered Predictive Maintenance System

## Hackathon Details

- Event: AI Internal Hackathon 2026
- Team: ByteClub
- Problem Statement: PS-09
- Domain: Manufacturing & Industry 4.0
- Team Leader: [Enter name]
- Team Members: [Enter names and roll numbers]
- College: [Enter college name]

## Project Overview

EnginePulse is an AI-powered predictive maintenance platform designed to predict the Remaining Useful Life (RUL) of industrial engines using historical sensor data.

The platform helps industries identify potential equipment failures, prioritize maintenance, reduce unexpected downtime and estimate maintenance costs.

## Key Features

- AI-powered Remaining Useful Life prediction
- Engine health monitoring
- Early-warning alerts
- Smart maintenance scheduling
- CSV sensor data upload
- Prediction uncertainty estimation
- Missing and noisy sensor data handling
- Maintenance cost simulator
- Interactive industrial motion dashboard
- Downloadable prediction and maintenance reports

## Technology Stack

- Python
- LightGBM
- Scikit-learn
- Pandas
- NumPy
- Streamlit
- Plotly
- Joblib
- HTML and CSS

## Dataset

NASA C-MAPSS FD001 Turbofan Engine Degradation Dataset.

- Training engines: 100
- Testing engines: 100
- Training records: 20,631
- Testing records: 13,096
- Sensors: 21
- Selected model sensors: 14

## Model Performance

| Metric | Result |
|---|---:|
| RMSE | 19.83 cycles |
| MAE | 14.75 cycles |
| NASA Score | 744.09 |
| Risk Classification Accuracy | 96% |
| Historical Early-Warning Detection | 90.91% |
| Average Warning Lead Time | 42.07 cycles |
| Baseline RMSE | 39.85 cycles |
| RMSE Improvement | 50.24% |
| Clean Data Processing Time | 0.2415 seconds for 100 engines |

The historical early-warning evaluation detected 30 of 33 eligible at-risk engines.

## Robustness Testing

| Test Condition | RMSE |
|---|---:|
| Normal sensor data | 19.83 |
| 10% randomly missing sensor values | 20.86 |
| Simulated Gaussian sensor noise | 19.75 |

## System Architecture

Sensor Dataset → Data Preprocessing → Feature Engineering → LightGBM Model → RUL Prediction → Risk Classification → Maintenance Recommendations → Interactive Dashboard

## Project Structure

```text
ByteClub/
├── data/
├── models/
├── docs/
├── notebooks/
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   ├── confidence.py
│   ├── evaluate.py
│   ├── robustness.py
│   ├── early_warning.py
│   └── upload.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Execution

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Download the NASA FD001 dataset and place the required files inside the data folder.

Run the preprocessing and model training pipeline:

```bash
python src/preprocessing.py
python src/train.py
python src/confidence.py
python src/evaluate.py
python src/robustness.py
python src/early_warning.py
```

Launch the application:

```bash
python -m streamlit run app.py
```

## Limitations

- The current prototype uses recorded NASA sensor data rather than physical IoT sensors.
- Prediction uncertainty ranges are approximate.
- Maintenance recommendations require industrial validation.
- Financial savings are simulated estimates.
- Performance results are specific to the evaluated dataset and test conditions.

## Future Enhancements

- Real-time IoT sensor integration
- Multi-machine industrial deployment
- Automated maintenance notifications
- Cloud-based fleet monitoring
- Advanced digital twin integration

## Developed By

Team ByteClub — AI Internal Hackathon 2026

EnginePulse — Intelligence Before Failure.