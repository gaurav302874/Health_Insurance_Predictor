from pathlib import Path
import sqlite3
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "best_model.joblib"
DB_PATH = ROOT / "prediction_history.db"

st.set_page_config(
    page_title="Health Insurance Cost Predictor",
    page_icon="🏥",
    layout="wide"
)


# ---------------- DATABASE ----------------

def create_database():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT,
            age INTEGER,
            dependants INTEGER,
            income REAL,
            genetic_risk REAL,
            plan TEXT,
            employment TEXT,
            gender TEXT,
            marital_status TEXT,
            bmi TEXT,
            smoking TEXT,
            region TEXT,
            medical_history TEXT,
            predicted_cost REAL
        )
    """)

    conn.commit()
    conn.close()


def save_prediction(data, cost):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO predictions (
            date, age, dependants, income, genetic_risk,
            plan, employment, gender, marital_status,
            bmi, smoking, region, medical_history, predicted_cost
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
        data["Age"],
        data["Number of Dependants"],
        data["Income in Lakhs"],
        data["Genetical Risk"],
        data["Insurance Plan"],
        data["Employment Status"],
        data["Gender"],
        data["Marital Status"],
        data["BMI Category"],
        data["Smoking Status"],
        data["Region"],
        data["Medical History"],
        cost
    ))

    conn.commit()
    conn.close()


def get_history():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM predictions ORDER BY id DESC",
        conn
    )
    conn.close()
    return df


create_database()


# ---------------- MODEL ----------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()


# ---------------- NAVIGATION ----------------

if "page" not in st.session_state:
    st.session_state.page = "home"


def go_to(page):
    st.session_state.page = page


# ---------------- HOME PAGE ----------------

if st.session_state.page == "home":

    st.markdown(
        """
        <div style="text-align:center; padding:65px 10px 35px 10px;">
            <h1 style="font-size:46px;">
                Health Insurance Cost Predictor
            </h1>
            <h3 style="color:gray; font-weight:normal;">
                A Machine Learning Based Project
            </h3>
            <p style="font-size:18px;">
                Predict estimated health insurance costs using
                machine learning.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    left, center, right = st.columns([1, 2, 1])

    with center:
        if st.button(
            "💰 Predict Insurance Cost",
            use_container_width=True
        ):
            go_to("predict")
            st.rerun()

        if st.button(
            "📋 View Prediction History",
            use_container_width=True
        ):
            go_to("history")
            st.rerun()


# ---------------- PREDICTION PAGE ----------------

elif st.session_state.page == "predict":

    st.title("💰 Health Insurance Cost Prediction")
    st.write("Enter the details below to estimate the insurance cost.")

    if st.button("⬅ Back to Home"):
        go_to("home")
        st.rerun()

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age", 18, 100, 25)

            dependants = st.number_input(
                "Number of Dependants", 0, 20, 0
            )

            income = st.number_input(
                "Income in Lakhs", 0.0, 100.0, 5.0, step=0.5
            )

            genetic_risk = st.number_input(
                "Genetical Risk", 0.0, 5.0, 0.0
            )

            plan = st.selectbox(
                "Insurance Plan",
                ["Bronze", "Silver", "Gold", "Platinum"]
            )

            employment = st.selectbox(
                "Employment Status",
                ["Salaried", "Self-Employed", "Unemployed"]
            )

        with col2:
            gender = st.selectbox(
                "Gender", ["Male", "Female", "Other"]
            )

            marital_status = st.selectbox(
                "Marital Status",
                ["Single", "Married", "Divorced", "Widowed"]
            )

            bmi = st.selectbox(
                "BMI Category",
                ["Normal", "Overweight", "Obese", "Underweight"]
            )

            smoking = st.selectbox(
                "Smoking Status", ["No", "Yes"]
            )

            region = st.selectbox(
                "Region",
                ["Northeast", "Northwest", "Southeast", "Southwest"]
            )

            medical_history = st.selectbox(
                "Medical History",
                ["No Major Disease", "Diabetes", "Heart Disease",
                 "High Blood Pressure", "Other"]
            )

        submitted = st.form_submit_button(
            "Predict Insurance Cost",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "Age": age,
            "Number of Dependants": dependants,
            "Income in Lakhs": income,
            "Genetical Risk": genetic_risk,
            "Insurance Plan": plan,
            "Employment Status": employment,
            "Gender": gender,
            "Marital Status": marital_status,
            "BMI Category": bmi,
            "Smoking Status": smoking,
            "Region": region,
            "Medical History": medical_history
        }])

        try:
            prediction = float(model.predict(input_data)[0])

            st.success("Prediction completed successfully!")

            st.metric(
                "Estimated Health Insurance Cost",
                f"₹ {prediction:,.2f}"
            )

            save_prediction(input_data.iloc[0].to_dict(), prediction)

            st.info("Your prediction has been added to the history.")

        except Exception as e:
            st.error(f"Prediction error: {e}")


# ---------------- HISTORY PAGE ----------------

elif st.session_state.page == "history":

    st.title("📋 Prediction History")
    st.write("View previously recorded predictions.")

    if st.button("⬅ Back to Home"):
        go_to("home")
        st.rerun()

    history = get_history()

    if history.empty:
        st.info("No prediction history available yet.")
    else:
        st.metric("Total Predictions", len(history))

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        csv = history.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇ Download History as CSV",
            data=csv,
            file_name="prediction_history.csv",
            mime="text/csv"
        )
