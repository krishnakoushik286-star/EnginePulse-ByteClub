import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np

from pathlib import Path
from src.predict import predict_engines

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_SENSORS = [
    "sensor_2", "sensor_3", "sensor_4",
    "sensor_7", "sensor_8", "sensor_9",
    "sensor_11", "sensor_12", "sensor_13",
    "sensor_14", "sensor_15", "sensor_17",
    "sensor_20", "sensor_21"
]


def upload_page():

    st.title("Smart Sensor Data Analysis")

    st.caption(
        "Upload compatible engine sensor data "
        "and generate AI-powered predictions."
    )

    st.info(
        "Upload a CSV file containing engine IDs, "
        "operating cycles and compatible sensor readings."
    )


        # Sample dataset
    sample_path = ROOT / "data" / "processed_test.csv"

    if sample_path.exists():
        sample = pd.read_csv(sample_path)

        st.download_button(
            "Download Sample Sensor Dataset",
            sample.to_csv(index=False),
            file_name="EnginePulse_Sample.csv",
            mime="text/csv"
        )

    else:
        st.info(
            "Cloud Mode: Upload your own compatible sensor CSV file."
        )

        template = pd.DataFrame(
            columns=["engine_id", "cycle"] + REQUIRED_SENSORS
        )

        st.download_button(
            "Download CSV Template",
            template.to_csv(index=False),
            file_name="EnginePulse_Template.csv",
            mime="text/csv"
        )
    uploaded_file = st.file_uploader(
        "Upload Engine Sensor Data",
        type=["csv"]
    )

    if uploaded_file is None:
        return

    try:

        data = pd.read_csv(uploaded_file)

        required = [
            "engine_id", "cycle"
        ] + REQUIRED_SENSORS

        missing_columns = [
            col for col in required
            if col not in data.columns
        ]

        if missing_columns:

            st.error(
                "Missing required columns: "
                + ", ".join(missing_columns)
            )

            return

        if data.empty:
            st.error("The uploaded CSV is empty.")
            return

        for col in ["engine_id", "cycle"]:

            data[col] = pd.to_numeric(
                data[col], errors="coerce"
            )

            if (
                data[col].isna().any()
                or not np.isfinite(data[col]).all()
                or (data[col] <= 0).any()
                or (data[col] % 1 != 0).any()
            ):
                st.error(
                    f"Invalid values in {col}. "
                    "Positive integers are required."
                )
                return

        if data.duplicated(
            ["engine_id", "cycle"]
        ).any():

            st.error(
                "Duplicate engine and cycle records found."
            )

            return

        for col in REQUIRED_SENSORS:

            data[col] = pd.to_numeric(
                data[col], errors="coerce"
            )

        data[REQUIRED_SENSORS] = (
            data[REQUIRED_SENSORS].replace(
                [np.inf, -np.inf], np.nan
            )
        )

        missing_values = int(
            data[REQUIRED_SENSORS]
            .isna().sum().sum()
        )

        if data[REQUIRED_SENSORS].notna().sum().sum() == 0:

            st.error("No usable sensor readings found.")
            return

        st.success("Dataset uploaded successfully!")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Engines",
            data["engine_id"].nunique()
        )

        c2.metric(
            "Sensor Records",
            len(data)
        )

        c3.metric(
            "Missing Sensor Values",
            missing_values
        )

        st.subheader("Dataset Preview")

        st.dataframe(
            data.head(10),
            width="stretch"
        )

        if st.button(
            "Run AI Analysis",
            type="primary"
        ):

            with st.spinner(
                "Analyzing engine sensor data..."
            ):

                results, elapsed = predict_engines(data)
            st.session_state["uploaded_sensors"] = data.copy()
            st.session_state["uploaded_predictions"] = results.copy()
            st.session_state["processing_time"] = elapsed

            st.success("AI analysis completed!")

            st.subheader("Fleet Health Analysis")

            a, b, c, d = st.columns(4)

            a.metric(
                "Healthy",
                int(
                    (results["Status"] == "Healthy").sum()
                )
            )

            b.metric(
                "Warning",
                int(
                    (results["Status"] == "Warning").sum()
                )
            )

            c.metric(
                "Critical",
                int(
                    (results["Status"] == "Critical").sum()
                )
            )

            d.metric(
                "Processing Time",
                f"{elapsed:.3f} sec"
            )

            fig = px.pie(
                results,
                names="Status",
                color="Status",
                hole=0.6,
                title="Uploaded Fleet Health Distribution",
                color_discrete_map={
                    "Healthy": "#22c55e",
                    "Warning": "#f59e0b",
                    "Critical": "#ef4444"
                }
            )

            fig.update_layout(
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

            st.subheader("AI Maintenance Report")

            results = results.sort_values(
                "predicted_RUL"
            )

            st.dataframe(
                results,
                width="stretch",
                hide_index=True
            )

            st.download_button(
                "Download AI Prediction Report",
                results.to_csv(index=False),
                file_name="EnginePulse_AI_Report.csv",
                mime="text/csv"
            )

    except Exception as error:

        st.error(
            f"Unable to process dataset: {error}"
        )