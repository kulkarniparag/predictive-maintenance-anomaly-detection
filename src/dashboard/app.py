
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.utils.prediction_engine import PredictiveMaintenanceEngine


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Predictive Maintenance Intelligence",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# CUSTOM STYLING
# ==================================================

st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
.block-container {
    padding-top: 1.5rem;
}
.metric-card {
    background: #1c2333;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #30394b;
}
.section-title {
    font-size: 22px;
    font-weight: 650;
    margin-bottom: 15px;
}
.small-text {
    color: #9ca3af;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# LOAD PREDICTION ENGINE
# ==================================================

@st.cache_resource
def load_engine():
    return PredictiveMaintenanceEngine()


try:
    engine = load_engine()
except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()


# ==================================================
# SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("⚙️ PM Intelligence")
st.sidebar.caption("Predictive Maintenance Platform")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Sensor Analytics",
        "Failure Diagnostics",
        "Model Performance",
        "Batch Analysis",
        "About Dataset"
    ]
)

st.sidebar.divider()
st.sidebar.caption("AI4I 2020 Predictive Maintenance")
st.sidebar.caption("Academic / Portfolio Application")


# ==================================================
# HEADER
# ==================================================

st.title("Predictive Maintenance Intelligence")
st.caption(
    "Machine failure prediction | Anomaly detection | "
    "Intelligent maintenance analytics"
)

st.divider()


# ==================================================
# MACHINE INPUT FUNCTION
# ==================================================

def machine_input():

    st.subheader("Machine Configuration")

    col1, col2 = st.columns(2)

    with col1:

        machine_type = st.selectbox(
            "Machine Type",
            ["L", "M", "H"]
        )

        air_temp = st.slider(
            "Air Temperature (K)",
            295.3, 304.5, 300.5, 0.1
        )

        process_temp = st.slider(
            "Process Temperature (K)",
            305.7, 313.8, 310.2, 0.1
        )

        rotational_speed = st.slider(
            "Rotational Speed (rpm)",
            1168, 2886, 1500, 1
        )

    with col2:

        torque = st.slider(
            "Torque (Nm)",
            3.8, 76.6, 45.0, 0.1
        )

        tool_wear = st.slider(
            "Tool Wear (minutes)",
            0, 253, 180, 1
        )

    return {
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
        "Type": machine_type
    }


def show_assessment(result, sensor_data):

    st.subheader("Machine Health Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Failure Probability",
        f"{result['failure_probability'] * 100:.2f}%"
    )

    c2.metric(
        "Failure Prediction",
        "FAILURE" if result["failure_prediction"] else "NORMAL"
    )

    c3.metric(
        "Anomaly Detection",
        "ANOMALY" if result["anomaly_detected"] else "NORMAL"
    )

    c4.metric("Risk Level", result["risk_level"])

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Failure Probability")

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=result["failure_probability"] * 100,
                number={"suffix": "%"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#38bdf8"},
                    "steps": [
                        {
                            "range": [
                                0,
                                result["decision_threshold"] * 100
                            ],
                            "color": "#14532d"
                        },
                        {
                            "range": [
                                result["decision_threshold"] * 100,
                                70
                            ],
                            "color": "#78350f"
                        },
                        {
                            "range": [70, 100],
                            "color": "#7f1d1d"
                        }
                    ]
                }
            )
        )

        fig.update_layout(
            height=300,
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.subheader("Anomaly Monitoring")

        if result["anomaly_detected"]:
            st.error("Unusual sensor behaviour detected")
        else:
            st.success("No anomaly detected")

        st.metric(
            "Anomaly Decision Score",
            result["anomaly_score"]
        )

        st.caption(
            "Isolation Forest anomaly score. Negative scores "
            "indicate an anomaly."
        )

    st.divider()

    st.subheader("Maintenance Recommendation")

    if result["risk_level"] == "HIGH":
        st.error(result["recommendation"])
    elif result["risk_level"] == "MEDIUM":
        st.warning(result["recommendation"])
    else:
        st.success(result["recommendation"])

    report = {
        "Machine Type": sensor_data["Type"],
        "Failure Probability": result["failure_probability"],
        "Failure Prediction": result["failure_prediction"],
        "Anomaly Detected": result["anomaly_detected"],
        "Anomaly Score": result["anomaly_score"],
        "Risk Level": result["risk_level"],
        "Recommendation": result["recommendation"]
    }

    for name, details in result["diagnostics"].items():
        report[f"{name} Probability"] = details["probability"]

    st.download_button(
        "Download Assessment CSV",
        pd.DataFrame([report]).to_csv(index=False),
        "machine_assessment.csv",
        "text/csv"
    )


# ==================================================
# PAGE 1: DASHBOARD
# ==================================================

if page == "Dashboard":

    st.header("Machine Health Dashboard")

    sensor_data = machine_input()

    if st.button("Analyze Machine", type="primary"):

        try:
            result = engine.predict(sensor_data)

            st.session_state["latest_result"] = result
            st.session_state["latest_sensor"] = sensor_data

        except Exception as error:
            st.error(f"Prediction failed: {error}")

    if "latest_result" in st.session_state:

        show_assessment(
            st.session_state["latest_result"],
            st.session_state["latest_sensor"]
        )

    else:
        st.info("Enter machine readings and click Analyze Machine.")


# ==================================================
# PAGE 2: SENSOR ANALYTICS
# ==================================================

elif page == "Sensor Analytics":

    st.header("Sensor Analytics")

    if "latest_sensor" not in st.session_state:

        st.info("Run a machine assessment first.")

    else:

        data = st.session_state["latest_sensor"]

        sensor_df = pd.DataFrame({
            "Sensor": [
                "Air Temperature",
                "Process Temperature",
                "Rotational Speed",
                "Torque",
                "Tool Wear"
            ],
            "Value": [
                data["Air temperature [K]"],
                data["Process temperature [K]"],
                data["Rotational speed [rpm]"],
                data["Torque [Nm]"],
                data["Tool wear [min]"]
            ]
        })

        fig = px.bar(
            sensor_df,
            x="Sensor",
            y="Value",
            title="Current Machine Sensor Readings",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(sensor_df, use_container_width=True)


# ==================================================
# PAGE 3: FAILURE DIAGNOSTICS
# ==================================================

elif page == "Failure Diagnostics":

    st.header("Failure Mechanism Diagnostics")

    if "latest_result" not in st.session_state:

        st.info("Run a machine assessment first.")

    else:

        diagnostics = st.session_state[
            "latest_result"
        ]["diagnostics"]

        diagnostic_df = pd.DataFrame([
            {
                "Mechanism": name,
                "Probability (%)": details["probability"] * 100,
                "Status": (
                    "Experimental"
                    if details["experimental_signal"]
                    else "Available"
                )
            }
            for name, details in diagnostics.items()
        ])

        fig = px.bar(
            diagnostic_df,
            x="Mechanism",
            y="Probability (%)",
            color="Mechanism",
            title="Failure Mechanism Model Scores",
            range_y=[0, 100],
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            diagnostic_df,
            use_container_width=True,
            hide_index=True
        )

        st.warning(
            "TWF is experimental due to weak test-set performance. "
            "Diagnostic scores are not confirmed physical diagnoses."
        )


# ==================================================
# PAGE 4: MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.header("Model Performance")

    report_path = ROOT / "reports"

    files = {
        "Overall Failure Classifier":
            report_path / "classification_model_comparison.csv",

        "Anomaly Detection":
            report_path / "anomaly_detection_results.csv",

        "Failure Diagnostics":
            report_path / "diagnostic_model_comparison.csv"
    }

    for title, path in files.items():

        st.subheader(title)

        if path.exists():

            df = pd.read_csv(path)

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.warning(f"Report not found: {path.name}")

    st.caption(
        "Results are based on the AI4I synthetic benchmark dataset. "
        "Metrics are experimental evaluation results, not industrial "
        "performance guarantees."
    )


# ==================================================
# PAGE 5: BATCH ANALYSIS
# ==================================================

elif page == "Batch Analysis":

    st.header("Batch Machine Assessment")

    st.write(
        "Upload a CSV containing sensor readings for multiple machines."
    )

    st.code(
        "Air temperature [K],Process temperature [K],"
        "Rotational speed [rpm],Torque [Nm],Tool wear [min],Type"
    )

    uploaded_file = st.file_uploader(
        "Upload Machine Sensor CSV",
        type=["csv"]
    )

    if uploaded_file:

        batch_df = pd.read_csv(uploaded_file)

        required_columns = [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
            "Type"
        ]

        if not all(col in batch_df.columns for col in required_columns):

            st.error("CSV is missing one or more required columns.")

        elif batch_df.empty:

            st.error("Uploaded CSV contains no machine records.")

        else:

            if st.button("Analyze All Machines", type="primary"):

                results = []
                errors = []

                progress = st.progress(0)

                for index, row in batch_df.iterrows():

                    try:

                        machine = {
                            col: row[col]
                            for col in required_columns
                        }

                        result = engine.predict(machine)

                        output = {
                            "Machine ID": index + 1,
                            "Failure Probability":
                                result["failure_probability"],
                            "Failure Prediction":
                                result["failure_prediction"],
                            "Anomaly Detected":
                                result["anomaly_detected"],
                            "Risk Level":
                                result["risk_level"]
                        }

                        for name, details in result["diagnostics"].items():
                            output[f"{name} Probability"] = (
                                details["probability"]
                            )

                        results.append(output)

                    except Exception as error:

                        errors.append({
                            "Machine ID": index + 1,
                            "Error": str(error)
                        })

                    progress.progress(
                        (index + 1) / len(batch_df)
                    )

                if results:

                    output_df = pd.DataFrame(results)

                    st.success(
                        f"Successfully analyzed {len(results)} machines."
                    )

                    st.dataframe(
                        output_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.download_button(
                        "Download Batch Results",
                        output_df.to_csv(index=False),
                        "batch_machine_assessment.csv",
                        "text/csv"
                    )

                if errors:

                    st.warning(
                        f"{len(errors)} records could not be analyzed."
                    )

                    st.dataframe(
                        pd.DataFrame(errors),
                        use_container_width=True,
                        hide_index=True
                    )


# ==================================================
# PAGE 6: DATASET INFORMATION
# ==================================================

elif page == "About Dataset":

    st.header("About the Dataset")

    st.subheader("AI4I 2020 Predictive Maintenance Dataset")

    st.write(
        "This project uses the AI4I 2020 Predictive Maintenance "
        "Dataset from the UCI Machine Learning Repository."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Records", "10,000")
    c2.metric("Features", "14")
    c3.metric("Failure Rate", "3.39%")

    st.subheader("Dataset Characteristics")

    st.write("""
    - Synthetic predictive maintenance benchmark.
    - Contains machine operating and sensor variables.
    - Includes an overall machine failure label.
    - Includes five failure mechanism flags.
    - Used for academic machine learning experimentation.
    """)

    st.subheader("Project Limitations")

    st.warning("""
    This application is trained and evaluated using synthetic benchmark
    data. It is not connected to real factory machinery or live IoT
    sensors. Predictions should not be used as standalone industrial
    safety or maintenance decisions.
    """)

    st.markdown(
        "[UCI Dataset — AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)"
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "Predictive Maintenance Intelligence | AI4I 2020 | "
    "Academic / Portfolio Project"
)
