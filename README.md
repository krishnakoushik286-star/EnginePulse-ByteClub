# EnginePulse
### Intelligence Before Failure

AI-Powered Predictive Maintenance System

## Hackathon Details

- Event: AI Internal Hackathon 2026
- Team: ByteClub
- Problem Statement: PS-09
- Domain: Manufacturing & Industry 4.0
- Team Leader: [D krishna koushik and 25ATA05286]
- Team Members: [P Tharun Kumar, 25ATA05415 ] [B.Syam Kumar , 25ATA05404] [S.Jagadish, 25ATA05050] [G.Mouna varshini, 25ATA05004] [P Venkata Jahnavi, 25ATA05214] [Ilaiya sree, 26ATA05l26] [Afifa , 25ATA05052]
- College: [GPCET]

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

```mermaid
flowchart TD
    A[NASA FD001 Dataset] --> C[Data Preprocessing]
    B[User CSV Upload] --> C
    C --> D[Missing Value Handling]
    D --> E[Feature Engineering]
    E --> F[LightGBM AI Model]
    F --> G[Remaining Useful Life Prediction]

    G --> H[Prediction Uncertainty]
    G --> I[Engine Health Index]
    G --> J[Risk Classification]

    J --> K[Healthy]
    J --> L[Warning]
    J --> M[Critical]

    K --> N[Maintenance Planner]
    L --> N
    M --> N

    H --> O[EnginePulse Dashboard]
    I --> O
    N --> O
    N --> P[Maintenance Cost Simulator]
    P --> O

    style A fill:#1e293b,color:#fff
    style B fill:#1e293b,color:#fff
    style F fill:#f59e0b,color:#000
    style G fill:#f59e0b,color:#000
    style K fill:#16a34a,color:#fff
    style L fill:#d97706,color:#fff
    style M fill:#dc2626,color:#fff
    style O fill:#111827,color:#fbbf24,stroke:#f59e0b
```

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
Sensor Dataset → Data Preprocessing → Feature Engineering → LightGBM Model → RUL Prediction → Risk Classification → Maintenance Recommendations → Interactive Dash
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
