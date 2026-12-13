from pathlib import Path
import sqlite3
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st

# ---------------- CONFIGURATION ----------------

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "best_model.joblib"
DB_PATH = ROOT / "prediction_history.db"

st.set_page_config(
    page_title="Health Insurance Price Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------- DESIGN / CSS ----------------

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(180deg, #f2faff 0%, #ffffff 75%, #e5f8f6 100%);
    }

    #MainMenu, footer, header {
        visibility: hidden;
    }

    .block-container {
        max-width: 1150px;
        padding-top: 1rem;
        padding-bottom: 3rem;
    }

    .navbar {
        background: #07334c;
        padding: 17px 24px;
        border-radius: 12px;
        color: white;
        margin-bottom: 28px;
        font-size: 17px;
        font-weight: 600;
        letter-spacing: .3px;
    }

    .hero {
        text-align: center;
        padding: 45px 15px 35px 15px;
        border-radius: 22px;
        background: linear-gradient(145deg, #edfaff, #ffffff);
    }

    .hero-illustration {
        font-size: 100px;
        line-height: 1.3;
        margin-bottom: 8px;
    }

    .hero h1 {
        color: #102c49;
        font-size: clamp(30px, 5vw, 48px);
        font-weight: 800;
        margin: 8px 0 12px 0;
    }

    .project-badge {
        display: inline-block;
        background: #d9f6ee;
        color: #087c70;
        padding: 8px 18px;
        border-radius: 25px;
        font-size: 14px;
        font-weight: 600;
        margin-bottom: 15px;
    }

    .hero-description {
        color: #526475;
        font-size: 17px;
        line-height: 1.7;
        max-width: 680px;
        margin: 0 auto;
    }

    .section-card {
        background: white;
        border: 1px solid #dceaf0;
        border-radius: 16px;
        padding: 22px;
        margin: 12px 0;
        box-shadow: 0 5px 20px rgba(20, 65, 90, .05);
    }

    h1, h2, h3 {
        color: #12344d;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        border-radius: 12px;
        min-height: 48px;
        font-weight: 650;
        border: 1px solid #087f80;
        transition: .2s ease;
    }

    div.stButton > button[kind="primary"],
    div.stFormSubmitButton > button {
        background: #078b83;
        color: white;
    }

    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        border-color: #075e67;
        color: #075e67;
    }

    div[data-testid="stMetric"] {
        background: #e8f7f7;
        border: 1px solid #ccebe9;
        border-radius: 14px;
        padding: 16px;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #dceaf0;
        border-radius: 12px;
    }

    .footer-text {
        text-align: center;
        color: #718494;
        font-size: 13px;
        padding-top: 35px;
    }

    @media (max-width: 600px) {
        .hero {
            padding: 25px 8px;
        }
        .hero-illustration {
            font-size: 75px;
        }
    }
</style>
""", unsafe_allow_html=True)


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


# ---------------- LOAD MODEL ----------------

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


def navigate(page):
    st.session_state.page = page


# Top navigation bar
st.markdown(
    '<div class="navbar">🏥 Health Insurance Price Predictor</div>',
    unsafe_allow_html=True
)

nav1, nav2, nav3, nav4 = st.columns(4)

with nav1:
    if st.button("⌂ Home", use_container_width=True):
        navigate("home")
        st.rerun()

with nav2:
    if st.button("▣ Predict", use_container_width=True):
        navigate("predict")
        st.rerun()

with nav3:
    if st.button("◷ History", use_container_width=True):
        navigate("history")
        st.rerun()

with nav4:
    if st.button("ⓘ About", use_container_width=True):
        navigate("about")
        st.rerun()


# ---------------- HOME PAGE ----------------
# ---------------- HOME PAGE ----------------

if st.session_state.page == "home":

    st.markdown("""
    <div class="hero">
        <div class="hero-illustration">🏥 🩺 💚</div>
        <h1>Health Insurance Price Predictor</h1>
        <div class="project-badge">
            ✧ A Machine Learning Based Project
        </div>
        <p class="hero-description">
            Predict the estimated health insurance cost based on
            personal, medical and lifestyle factors using a trained
            Machine Learning model.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    left, center1, center2, right = st.columns([1, 2, 2, 1])

    with center1:
        if st.button(
            "▣ Predict Insurance Price →",
            type="primary",
            use_container_width=True,
            key="home_predict"
        ):
            navigate("predict")
            st.rerun()

    with center2:
        if st.button(
            "◷ Prediction History →",
            use_container_width=True,
            key="home_history"
        ):
            navigate("history")
            st.rerun()

    st.markdown("""
    <div class="footer-text">
        Health Insurance Price Predictor | Machine Learning Project
    </div>
    """, unsafe_allow_html=True)


  
        


# ---------------- PREDICTION PAGE ----------------

elif st.session_state.page == "predict":

    st.title("💰 Health Insurance Cost Prediction")
    st.write("Enter the details below to estimate the insurance cost.")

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
            type="primary",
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

    history = get_history()

    if history.empty:

        st.info("No prediction history available yet.")

        st.markdown("""
        <div class="section-card" style="text-align:center;">
            <div style="font-size:55px;">📋</div>
            <h3>No Predictions Yet</h3>
            <p style="color:#718494;">
                Your completed predictions will appear here.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Start Your First Prediction", type="primary"):
            navigate("predict")
            st.rerun()

    else:

        st.metric("Total Predictions", len(history))

        st.subheader("Previous Predictions")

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


# ---------------- ABOUT PAGE ----------------

elif st.session_state.page == "about":

    st.title("ⓘ About This Project")

    st.markdown("""
    <div class="section-card">

    ### Health Insurance Price Predictor

    This project uses Machine Learning to estimate health
    insurance costs based on the information entered by the user.

    **Project features**

    - Machine Learning based cost prediction
    - Personal and lifestyle input fields
    - Prediction history
    - CSV export of prediction records
    - Interactive Streamlit interface

    **Technology used**

    - Python
    - Pandas
    - Scikit-learn
    - Joblib
    - Streamlit
    - SQLite

    </div>
    """, unsafe_allow_html=True)



