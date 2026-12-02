import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Predictive Maintenance System",
    page_icon="⚙️",
    layout="centered"
)


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

MODEL_PATH = Path(__file__).parent / "model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# Check whether model exists
if not MODEL_PATH.exists():
    st.error(
        "Trained model not found. Please place model.joblib "
        "in the same folder as app.py."
    )
    st.stop()

try:
    model = load_model()

except Exception as e:
    st.error(f"Error loading trained model: {e}")
    st.stop()


# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("⚙️ Predictive Maintenance System")

st.write(
    "Machine learning-based prediction of machine failure "
    "using operating and sensor parameters."
)

st.divider()


# --------------------------------------------------
# INPUT SECTION
# --------------------------------------------------

st.subheader("Machine Parameters")

with st.form("prediction_form"):

    machine_type = st.selectbox(
        "Machine Type",
        ["L", "M", "H"]
    )

    air_temperature = st.number_input(
        "Air Temperature (K)",
        min_value=295.3,
        max_value=304.5,
        value=300.0,
        step=0.1
    )

    process_temperature = st.number_input(
        "Process Temperature (K)",
        min_value=305.7,
        max_value=313.8,
        value=310.0,
        step=0.1
    )

    rotational_speed = st.number_input(
        "Rotational Speed (RPM)",
        min_value=1168,
        max_value=2886,
        value=1500,
        step=1
    )

    torque = st.number_input(
        "Torque (Nm)",
        min_value=3.8,
        max_value=76.6,
        value=40.0,
        step=0.1
    )

    tool_wear = st.number_input(
        "Tool Wear (minutes)",
        min_value=0,
        max_value=253,
        value=150,
        step=1
    )

    submitted = st.form_submit_button(
        "🔍 Predict Machine Failure",
        use_container_width=True
    )


# --------------------------------------------------
# VALIDATION + PREDICTION
# --------------------------------------------------

if submitted:

    # Validate temperature relationship
    if process_temperature <= air_temperature:

        st.error(
            "Process temperature should be greater than "
            "air temperature."
        )

    else:

        # Create input DataFrame using EXACT
        # feature names used during training

        input_data = pd.DataFrame([{
            "Type": machine_type,
            "Air temperature [K]": air_temperature,
            "Process temperature [K]": process_temperature,
            "Rotational speed [rpm]": rotational_speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear
        }])

        try:

            # Actual prediction from saved model
            prediction = model.predict(input_data)[0]

            st.divider()
            st.subheader("Prediction Result")

            if prediction == 1:

                st.error(
                    "⚠️ MACHINE FAILURE PREDICTED"
                )

            else:

                st.success(
                    "✅ NO MACHINE FAILURE PREDICTED"
                )

            # Probability, if supported by model
            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(input_data)[0]

                classes = list(model.classes_)

                if 1 in classes:

                    failure_probability = (
                        probabilities[classes.index(1)]
                    )

                    st.metric(
                        "Estimated Failure Probability",
                        f"{failure_probability:.2%}"
                    )

            st.write("### Input Parameters")

            display_data = pd.DataFrame({
                "Parameter": [
                    "Machine Type",
                    "Air Temperature",
                    "Process Temperature",
                    "Rotational Speed",
                    "Torque",
                    "Tool Wear"
                ],

                "Value": [
                    machine_type,
                    f"{air_temperature} K",
                    f"{process_temperature} K",
                    f"{rotational_speed} RPM",
                    f"{torque} Nm",
                    f"{tool_wear} min"
                ]
            })

            st.table(display_data)

            st.caption(
                "Prediction generated using the trained Random Forest "
                "model."
            )

        except Exception as e:

            st.error(
                f"Prediction could not be generated: {e}"
            )