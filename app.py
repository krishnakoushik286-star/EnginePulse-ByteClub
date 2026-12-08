import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json

from pathlib import Path
from src.predict import predict_engines
from src.upload import upload_page

ROOT = Path(__file__).resolve().parent

# Page configuration
st.set_page_config(
    page_title="EnginePulse",
    page_icon="⚙️",
    layout="wide"
)

# Load prediction confidence
with open(ROOT / "models" / "confidence.json") as file:
    confidence = json.load(file)

error_margin = confidence["error_margin"]

# Load datasets
benchmark_df = pd.read_csv(
    ROOT / "data" / "predictions.csv"
)

df = benchmark_df.copy()

if "uploaded_predictions" in st.session_state:
    df = st.session_state["uploaded_predictions"].copy()

sensor_path = ROOT / "data" / "processed_test.csv"

if "uploaded_sensors" in st.session_state:

    sensors = st.session_state["uploaded_sensors"].copy()

    st.sidebar.success(
        "Uploaded sensor data connected"
    )

elif sensor_path.exists():

    sensors = pd.read_csv(sensor_path)

else:

    sensors = pd.DataFrame()

    st.sidebar.info(
        "Cloud Mode: Upload sensor data to enable live monitoring."
    )
# Calculate health index
df["Health"] = (
    df["predicted_RUL"] / 125 * 100
).clip(0, 100).round(1)

# Risk classification
def get_status(rul):
    if rul <= 20:
        return "Critical"
    elif rul <= 50:
        return "Warning"
    return "Healthy"

df["Status"] = df["predicted_RUL"].apply(get_status)

COLORS = {
    "Healthy": "#22c55e",
    "Warning": "#f59e0b",
    "Critical": "#ef4444"
}

# Industrial Motion UI
st.markdown("""
<style>
.stApp {background: radial-gradient(ellipse at 85% 0%, #34230d 0%, transparent 42%), #101114; color:#f4f1eb;}
.stApp::before {content:''; position:fixed; inset:0; pointer-events:none; opacity:.12; background-image:linear-gradient(#a17a38 1px,transparent 1px),linear-gradient(90deg,#a17a38 1px,transparent 1px); background-size:48px 48px; animation:gridmove 18s linear infinite;}
@keyframes gridmove {to{background-position:48px 48px;}}
[data-testid="stHeader"] {background:#101114dd;}
[data-testid="stSidebar"] {background:linear-gradient(160deg,#24221e,#111215 65%); border-right:1px solid #57462c;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:9px; border-radius:7px; transition:background .2s;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#49351a;}
[data-testid="stMetric"] {background:linear-gradient(145deg,#252629,#17181b); padding:18px; border:1px solid #49443a; border-top:2px solid #ffb547; border-radius:10px; transition:transform .25s,box-shadow .25s;}
[data-testid="stMetric"]:hover {transform:translateY(-4px);box-shadow:0 8px 30px #ffb54722;}
[data-testid="stMetricValue"] {color:#ffc46b; font-variant-numeric:tabular-nums;}
h1,h2,h3 {color:#f5e5cb !important; letter-spacing:-.025em;}
.stButton > button,.stDownloadButton > button {background:#ffb547;color:#17120a;border:0;border-radius:7px;font-weight:700;}
[data-testid="stPlotlyChart"] {border:1px solid #39362f;border-radius:12px;overflow:hidden;}
.ep-hero {position:relative;overflow:hidden;display:flex;align-items:center;justify-content:space-between;gap:20px;padding:30px;border:1px solid #70502a;border-radius:14px;background:linear-gradient(110deg,#211c15,#17191d);margin-bottom:24px;animation:appear .65s ease-out;}
.ep-hero h1 {font-size:clamp(30px,5vw,64px);margin:8px 0;line-height:1;}
.ep-tag {color:#ffb547;font:700 12px monospace;letter-spacing:3px;}
.ep-muted {color:#c3b8a7;font-size:14px;}
.ep-radar {position:relative;flex:0 0 150px;height:150px;border-radius:50%;border:1px solid #9a7239;background:repeating-radial-gradient(circle,transparent 0 23px,#9a723955 24px 25px),linear-gradient(90deg,transparent 49%,#9a723955 50%,transparent 51%),linear-gradient(transparent 49%,#9a723955 50%,transparent 51%);overflow:hidden;}
.ep-radar:after {content:'';position:absolute;inset:0;background:conic-gradient(from 0deg,transparent 0deg,transparent 285deg,#ffb54766 359deg,#ffb547 360deg);animation:spin 5s linear infinite;}
@keyframes spin {to{transform:rotate(360deg);}}
@keyframes appear {from{opacity:0;transform:translateY(8px);}to{opacity:1;transform:translateY(0);}}
.ep-dot {display:inline-block;width:9px;height:9px;border-radius:50%;background:#39e6a0;margin-right:8px;animation:pulse 2s infinite;}
@keyframes pulse {50%{box-shadow:0 0 0 7px #39e6a000;}0%,100%{box-shadow:0 0 0 0 #39e6a066;}}
.ep-critical {border-left:3px solid #ff5268;background:#321b20;padding:12px 16px;margin:8px 0;border-radius:6px;animation:alertglow 3s infinite;}
@keyframes alertglow {50%{box-shadow:inset 0 0 18px #ff526822;}}
.ep-engine {background:#18191c;border:1px solid #49443a;border-radius:12px;padding:15px;text-align:center;margin:12px 0;}
.ep-rotor {transform-origin:70px 70px;animation:spin 4s linear infinite;}
.ep-wave {stroke-dasharray:18 8;animation:flow 2s linear infinite;}
@keyframes flow {to{stroke-dashoffset:-52;}}
@media(max-width:650px){.ep-radar{display:none}.ep-hero{padding:20px;}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important;}}
</style>
""", unsafe_allow_html=True)

import plotly.io as pio
pio.templates["enginepulse"] = go.layout.Template(layout=go.Layout(
    paper_bgcolor="#18191c", plot_bgcolor="#18191c", font=dict(color="#eee5d8"),
    colorway=["#ffb547", "#39e6a0", "#ff5268", "#a6a9b0"],
    xaxis=dict(gridcolor="#343331"), yaxis=dict(gridcolor="#343331")
))
pio.templates.default = "plotly_dark+enginepulse"

def engine_visual(health, status):
    color = COLORS.get(status, "#ffb547")
    st.markdown(f"""<div class="ep-engine"><div class="ep-tag">ENGINE DIGITAL TWIN / SCHEMATIC</div>
    <svg viewBox="0 0 460 140" style="width:100%;max-width:560px" role="img" aria-label="Illustrative engine schematic">
    <path d="M70 24 L310 40 L420 54 L420 86 L310 100 L70 116 Z" fill="#25272b" stroke="{color}" stroke-width="2"/>
    <g class="ep-rotor" fill="none" stroke="{color}" stroke-width="5"><circle cx="70" cy="70" r="39"/><path d="M70 32V108 M32 70H108 M43 43L97 97 M43 97L97 43"/></g>
    <path d="M125 70H405" stroke="{color}" stroke-width="3" class="ep-wave"/>
    <g stroke="#a6a9b0" stroke-width="3"><path d="M150 42V98 M175 43V97 M200 45V95 M260 48V92 M280 49V91 M300 50V90"/></g>
    </svg><div style="color:{color};font-weight:700">{status} · {float(health):.1f}% estimated health</div>
    <div class="ep-muted">Illustrative motion only — not physical telemetry or a physics simulation.</div></div>""", unsafe_allow_html=True)

# Sidebar navigation
st.sidebar.title("⚙️ EnginePulse")

st.sidebar.caption(
    "Industrial Intelligence Platform"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Live AI Monitoring",
        "Engine Monitoring",
        "Maintenance Planner",
        "Upload Sensor Data",
        "Cost Simulator",
        "Model Predictions"
    ]
)

st.sidebar.divider()

st.sidebar.markdown('<span class="ep-dot"></span> MODEL INTERFACE READY', unsafe_allow_html=True)

st.sidebar.info(
    "Dataset: NASA C-MAPSS FD001"
)

st.sidebar.caption(
    "PS-09 | Manufacturing & Industry 4.0"
)


# Health gauge function
def health_gauge(health):

    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=health,
        title={"text": "Estimated Engine Health"},
        number={"suffix": "%"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#ffb547"},
            "steps": [
                {
                    "range": [0, 16],
                    "color": "#ef4444"
                },
                {
                    "range": [16, 40],
                    "color": "#f59e0b"
                },
                {
                    "range": [40, 100],
                    "color": "#22c55e"
                }
            ]
        }
    ))

    gauge.update_layout(
        template="plotly_dark+enginepulse",
        height=350
    )

    return gauge


# Prediction uncertainty function
def show_confidence(predicted_rul):

    lower = max(0, predicted_rul - error_margin)
    upper = predicted_rul + error_margin

    st.subheader("AI Prediction Confidence")

    p1, p2, p3 = st.columns(3)

    p1.metric(
        "Lower Estimate",
        f"{lower:.1f} cycles"
    )

    p2.metric(
        "Predicted RUL",
        f"{predicted_rul:.1f} cycles"
    )

    p3.metric(
        "Upper Estimate",
        f"{upper:.1f} cycles"
    )

    st.caption(
        "Estimated uncertainty range based on the "
        "90th percentile of validation errors from "
        "20 held-out engines. Not a guaranteed "
        "90% confidence interval."
    )

    st.info(
        f"Estimated remaining life range: "
        f"{lower:.1f} to {upper:.1f} cycles."
    )

    if lower <= 20:
        st.warning(
            "The lower prediction estimate indicates "
            "potential maintenance risk."
        )


# ==================================================
# PAGE 1: OVERVIEW
# ==================================================

if page == "Overview":

    st.markdown("""<div class="ep-hero"><div><div class="ep-tag">BYTECLUB / INDUSTRIAL INTELLIGENCE / PS-09</div><h1>ENGINE<span style="color:#ffb547">PULSE</span></h1><div class="ep-muted">Intelligence before failure. &nbsp; | &nbsp; NASA FD001 simulation</div><p class="ep-muted"><span class="ep-dot"></span>Prediction interface online · decorative radar</p></div><div class="ep-radar"></div></div>""", unsafe_allow_html=True)

    st.caption(
        "Predict Failures. Prevent Downtime."
    )

    st.subheader("Industrial Fleet Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Engines",
        len(df)
    )

    c2.metric(
        "Healthy Engines",
        int((df["Status"] == "Healthy").sum())
    )

    c3.metric(
        "Warning Engines",
        int((df["Status"] == "Warning").sum())
    )

    c4.metric(
        "Critical Engines",
        int((df["Status"] == "Critical").sum())
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        fig = px.pie(
            df,
            names="Status",
            hole=0.65,
            title="Fleet Health Distribution",
            color="Status",
            color_discrete_map=COLORS
        )

        fig.update_layout(
            template="plotly_dark+enginepulse"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:

        fig = px.bar(
            df.sort_values(
                "predicted_RUL"
            ).head(15),
            x="engine_id",
            y="predicted_RUL",
            color="Status",
            title="Top 15 At-Risk Engines",
            color_discrete_map=COLORS
        )

        fig.update_layout(
            template="plotly_dark+enginepulse"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    st.subheader("Early Warning Alerts")

    critical = df[
        df["Status"] == "Critical"
    ].sort_values("predicted_RUL")

    if critical.empty:

        st.success(
            "No critical engines detected."
        )

    else:

        for _, row in critical.iterrows():

            st.markdown(f'<div class="ep-critical">ENGINE {int(row["engine_id"]):03d} · Urgent inspection · {row["predicted_RUL"]:.1f} cycles estimated remaining</div>', unsafe_allow_html=True)

    st.subheader("Fleet Status Report")

    st.dataframe(
        df[
            [
                "engine_id",
                "predicted_RUL",
                "Health",
                "Status"
            ]
        ],
        width="stretch",
        hide_index=True
    )


# ==================================================
# PAGE 2: LIVE AI MONITORING
# ==================================================

elif page == "Live AI Monitoring":
    if sensors.empty:
        st.warning("Sensor dataset is unavailable in cloud mode.")
        st.info("Please visit Upload Sensor Data to analyse your engine readings.")
        st.stop()

    st.title("Live AI Monitoring")

    st.caption(
        "Fresh AI predictions from recorded sensor data"
    )

    st.info(
        "Simulation Mode: NASA C-MAPSS sensor history"
    )

    engine = st.selectbox(
        "Select Engine",
        sorted(sensors["engine_id"].unique())
    )

    history = sensors[
        sensors["engine_id"] == engine
    ].sort_values("cycle")

    cycle = st.slider(
        "Simulate Operating Cycle",
        min_value=int(history["cycle"].min()),
        max_value=int(history["cycle"].max()),
        value=int(history["cycle"].max())
    )

    current_data = history[
        history["cycle"] <= cycle
    ]

    results, elapsed = predict_engines(
        current_data
    )

    row = results.iloc[0]

    st.subheader("Live AI Analysis")
    engine_visual(row["Health"], row["Status"])

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Remaining Useful Life",
        f"{row['predicted_RUL']:.1f} cycles"
    )

    c2.metric(
        "Health Index",
        f"{row['Health']:.1f}%"
    )

    c3.metric(
        "Risk Status",
        row["Status"]
    )

    c4.metric(
        "Processing Time",
        f"{elapsed * 1000:.1f} ms"
    )

    if row["Status"] == "Critical":

        st.error(
            "CRITICAL ALERT: Immediate inspection "
            "recommended."
        )

    elif row["Status"] == "Warning":

        st.warning(
            "WARNING: Schedule preventive maintenance."
        )

    else:

        st.success(
            "Engine classified as low risk "
            "by the current model."
        )

    st.divider()

    show_confidence(
        float(row["predicted_RUL"])
    )

    st.subheader("Maintenance Recommendation")

    st.metric(
        "Suggested Service Within",
        f"{row['Service_within_cycles']} cycles"
    )

    st.plotly_chart(
        health_gauge(row["Health"]),
        width="stretch"
    )

    st.subheader("Live Sensor Trends")

    selected_sensor = st.selectbox(
        "Select Sensor",
        [f"sensor_{i}" for i in range(1, 22)]
    )

    fig = px.line(
        current_data,
        x="cycle",
        y=selected_sensor,
        title=f"Engine {engine} - Sensor History"
    )

    fig.update_traces(
        line_color="#ffb547"
    )

    fig.update_layout(
        template="plotly_dark+enginepulse"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.subheader("Latest Sensor Readings")

    st.dataframe(
        current_data.tail(5),
        width="stretch",
        hide_index=True
    )


# ==================================================
# PAGE 3: ENGINE MONITORING
# ==================================================

elif page == "Engine Monitoring":
    if sensors.empty:
        st.warning("Engine sensor history is unavailable in cloud mode.")
        st.info("Use Upload Sensor Data to generate engine predictions.")
        st.stop()

    st.title("Engine Monitoring")

    engine = st.selectbox(
        "Select Engine",
        df["engine_id"].tolist()
    )

    row = df[
        df["engine_id"] == engine
    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Engine ID",
        int(engine)
    )

    c2.metric(
        "Predicted RUL",
        f"{row['predicted_RUL']:.1f} cycles"
    )

    c3.metric(
        "Risk Status",
        row["Status"]
    )

    engine_visual(row["Health"], row["Status"])

    st.plotly_chart(
        health_gauge(row["Health"]),
        width="stretch"
    )

    show_confidence(
        float(row["predicted_RUL"])
    )

    st.subheader("Historical Sensor Trends")

    sensor = st.selectbox(
        "Select Sensor",
        [f"sensor_{i}" for i in range(1, 22)]
    )

    engine_data = sensors[
        sensors["engine_id"] == engine
    ]

    fig = px.line(
        engine_data,
        x="cycle",
        y=sensor,
        title=f"Engine {engine} - {sensor}"
    )

    fig.update_traces(
        line_color="#ffb547"
    )

    fig.update_layout(
        template="plotly_dark+enginepulse"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


# ==================================================
# PAGE 4: MAINTENANCE PLANNER
# ==================================================

elif page == "Maintenance Planner":

    st.title("Smart Maintenance Planner")

    st.caption(
        "AI-powered maintenance priority scheduling"
    )

    planner = df.sort_values(
        "predicted_RUL"
    ).copy()

    def recommendation(rul):

        if rul <= 20:
            return "Urgent inspection"

        elif rul <= 50:
            return "Schedule maintenance soon"

        return "Continue monitoring"

    planner["Recommendation"] = (
        planner["predicted_RUL"].apply(
            recommendation
        )
    )

    planner["Service Within (Cycles)"] = (
        planner["predicted_RUL"] - 20
    ).clip(lower=0).astype(int)

    planner["Lower RUL Estimate"] = (
        planner["predicted_RUL"] - error_margin
    ).clip(lower=0).round(1)

    planner.insert(
        0,
        "Priority",
        range(1, len(planner) + 1)
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Urgent Inspections",
        int((planner["Status"] == "Critical").sum())
    )

    c2.metric(
        "Upcoming Maintenance",
        int((planner["Status"] == "Warning").sum())
    )

    c3.metric(
        "Routine Monitoring",
        int((planner["Status"] == "Healthy").sum())
    )

    selected_status = st.selectbox(
        "Filter by Risk Status",
        [
            "All Engines",
            "Critical",
            "Warning",
            "Healthy"
        ]
    )

    if selected_status != "All Engines":

        planner = planner[
            planner["Status"] == selected_status
        ]

    report = planner[
        [
            "Priority",
            "engine_id",
            "predicted_RUL",
            "Lower RUL Estimate",
            "Health",
            "Status",
            "Service Within (Cycles)",
            "Recommendation"
        ]
    ]

    st.dataframe(
        report,
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "Download Maintenance Report",
        report.to_csv(index=False),
        file_name="EnginePulse_Report.csv",
        mime="text/csv"
    )

    st.caption(
        "Maintenance recommendations use a provisional "
        "20-cycle safety margin."
    )


# ==================================================
# PAGE 5: COST SIMULATOR
# ==================================================

elif page == "Cost Simulator":

    st.title("Maintenance Cost Simulator")

    st.caption(
        "Compare maintenance strategies and "
        "estimate potential financial savings."
    )

    st.info(
        "Business Simulation Mode - Adjust the "
        "assumptions to match your factory."
    )

    st.subheader("Factory Configuration")

    c1, c2 = st.columns(2)

    with c1:

        machines = st.number_input(
            "Number of Machines",
            min_value=1,
            max_value=10000,
            value=100
        )

        repair_cost = st.number_input(
            "Breakdown Repair Cost (₹)",
            min_value=1000,
            value=100000,
            step=5000
        )

        service_cost = st.number_input(
            "Preventive Service Cost (₹)",
            min_value=100,
            value=15000,
            step=1000
        )

        failures = st.slider(
            "Expected Annual Failures (%)",
            0, 100, 30
        )

        downtime_cost = st.number_input(
            "Downtime Cost Per Hour (₹)",
            min_value=0,
            value=25000,
            step=1000
        )

    with c2:

        downtime_hours = st.number_input(
            "Hours Lost Per Breakdown",
            min_value=1,
            value=8
        )

        scheduled_services = st.slider(
            "Scheduled Services Per Machine Per Year",
            1, 12, 4
        )

        detection_rate = st.slider(
            "Assumed AI Failure Detection Rate (%)",
            0, 100, 85
        )

        scheduled_prevention = st.slider(
            "Scheduled Maintenance Effectiveness (%)",
            0, 100, 60
        )

        false_alerts = st.slider(
            "Additional AI Service Events (%)",
            0, 100, 10
        )

    expected_failures = (
        machines * failures / 100
    )

    breakdown_cost = (
        repair_cost
        + downtime_cost * downtime_hours
    )

    # Reactive maintenance
    reactive = (
        expected_failures * breakdown_cost
    )

    # Scheduled maintenance
    scheduled = (
        machines
        * scheduled_services
        * service_cost
        + expected_failures
        * (1 - scheduled_prevention / 100)
        * breakdown_cost
    )

    # AI predictive maintenance
    caught_failures = (
        expected_failures
        * detection_rate / 100
    )

    missed_failures = (
        expected_failures - caught_failures
    )

    extra_services = (
        machines * false_alerts / 100
    )

    predictive = (
        (caught_failures + extra_services)
        * service_cost
        + missed_failures * breakdown_cost
    )

    savings = reactive - predictive

    savings_percent = (
        savings / reactive * 100
        if reactive > 0 else 0
    )

    st.divider()

    st.subheader(
        "Estimated Annual Maintenance Costs"
    )

    a, b, c = st.columns(3)

    a.metric(
        "Reactive Maintenance",
        f"₹{reactive:,.0f}"
    )

    b.metric(
        "Scheduled Maintenance",
        f"₹{scheduled:,.0f}"
    )

    c.metric(
        "AI Predictive Maintenance",
        f"₹{predictive:,.0f}"
    )

    comparison = pd.DataFrame({

        "Strategy": [
            "Reactive",
            "Scheduled",
            "AI Predictive"
        ],

        "Annual Cost": [
            reactive,
            scheduled,
            predictive
        ]

    })

    fig = px.bar(
        comparison,
        x="Strategy",
        y="Annual Cost",
        color="Strategy",
        text_auto=".3s",
        title="Annual Maintenance Cost Comparison",
        color_discrete_map={
            "Reactive": "#ef4444",
            "Scheduled": "#f59e0b",
            "AI Predictive": "#22c55e"
        }
    )

    fig.update_layout(
        template="plotly_dark+enginepulse",
        showlegend=False
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.subheader("Potential Business Impact")

    x, y, z = st.columns(3)

    x.metric(
        "Annual Savings vs Reactive",
        f"₹{savings:,.0f}"
    )

    y.metric(
        "Cost Reduction",
        f"{savings_percent:.1f}%"
        if reactive > 0 else "N/A"
    )

    z.metric(
        "Assumed Failures Prevented",
        f"{caught_failures:.1f}"
    )

    if savings > 0:

        st.success(
            f"EnginePulse could save approximately "
            f"₹{savings:,.0f} annually under "
            f"these assumptions."
        )

    else:

        st.warning(
            "Predictive maintenance does not reduce "
            "costs under the current assumptions."
        )

    st.download_button(
        "Download Cost Analysis",
        comparison.to_csv(index=False),
        file_name="EnginePulse_Cost_Analysis.csv",
        mime="text/csv"
    )

    st.caption(
        "All financial results are simulated estimates. "
        "The assumed detection rate is not a measured "
        "model result. The simulator assumes detected "
        "failures can be prevented through servicing."
    )


# ==================================================
# PAGE 6: MODEL PREDICTIONS
# ==================================================

elif page == "Model Predictions":

    df = benchmark_df.copy()

    df["Health"] = (
        df["predicted_RUL"] / 125 * 100
    ).clip(0, 100).round(1)

    df["Status"] = df["predicted_RUL"].apply(get_status)

    st.title("AI Model Performance")

    st.caption(
        "Evaluation using NASA C-MAPSS FD001"
    )
    errors = (
        df["predicted_RUL"] - df["actual_RUL"]
    )

    rmse = (
        (errors ** 2).mean()
    ) ** 0.5

    mae = errors.abs().mean()

    import numpy as np

    nasa_score = np.sum(
        np.where(
            errors < 0,
            np.expm1(-errors / 13),
            np.expm1(errors / 10)
        )
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "RMSE",
        f"{rmse:.2f} cycles"
    )

    c2.metric(
        "MAE",
        f"{mae:.2f} cycles"
    )

    c3.metric(
        "NASA Score",
        f"{nasa_score:.2f}"
    )

    c4.metric(
        "Engines Tested",
        len(df)
    )

    st.divider()

    fig = px.scatter(
        df,
        x="actual_RUL",
        y="predicted_RUL",
        hover_data=["engine_id"],
        color="Status",
        color_discrete_map=COLORS,
        title="Actual vs Predicted Remaining Useful Life"
    )

    limit = max(
        df["actual_RUL"].max(),
        df["predicted_RUL"].max()
    )

    fig.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=limit,
        y1=limit,
        line=dict(
            color="white",
            dash="dash"
        )
    )

    fig.update_layout(
        template="plotly_dark+enginepulse"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.subheader("Prediction Error Distribution")

    fig = px.histogram(
        errors,
        nbins=30,
        title="RUL Prediction Errors",
        labels={"value": "Error in Cycles"}
    )

    fig.update_layout(
        template="plotly_dark+enginepulse"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.subheader("Reliability Lab")
    st.caption("Saved local evaluation reports. Historical and controlled tests are not field guarantees.")
    for filename, label in [("evaluation.json", "Baseline and risk classification"), ("early_warning.json", "Historical early warning"), ("robustness.json", "Missing and noisy sensor tests")]:
        with st.expander(label):
            report_path = ROOT / "models" / filename
            if report_path.exists():
                try:
                    st.json(json.loads(report_path.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    st.warning("Report could not be read. Rerun its evaluation script.")
            else:
                st.info("Report not found. Run the corresponding evaluation script.")

    st.subheader("Model Prediction Report")

    st.dataframe(
        df,
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "Download Model Predictions",
        df.to_csv(index=False),
        file_name="EnginePulse_Predictions.csv",
        mime="text/csv"
    )


elif page == "Upload Sensor Data":
    upload_page()


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "EnginePulse | AI Predictive Maintenance | PS-09"
)

st.caption(
    "Developed by Team ByteClub | AI Internal Hackathon 2026"
)
