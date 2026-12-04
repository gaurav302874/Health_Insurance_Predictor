
import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)

n = 5000

data = pd.DataFrame({
    "Age": np.random.randint(18, 81, n),
    "Number of Dependants": np.random.randint(0, 6, n),
    "Income in Lakhs": np.round(np.random.uniform(1, 30, n), 2),
    "Genetical Risk": np.random.randint(0, 6, n),
    "Insurance Plan": np.random.choice(["Bronze", "Silver", "Gold", "Platinum"], n),
    "Employment Status": np.random.choice(["Salaried", "Self-Employed", "Unemployed", "Retired"], n),
    "Gender": np.random.choice(["Male", "Female", "Other"], n),
    "Marital Status": np.random.choice(["Unmarried", "Married", "Divorced", "Widowed"], n),
    "BMI Category": np.random.choice(["Normal", "Underweight", "Overweight", "Obese"], n),
    "Smoking Status": np.random.choice(["No Smoking", "Occasional", "Regular"], n),
    "Region": np.random.choice(["Northwest", "Northeast", "South", "East", "West", "Central"], n),
    "Medical History": np.random.choice(["No Disease", "Diabetes", "High Blood Pressure", "Heart Disease", "Asthma", "Multiple Conditions"], n)
})

plan_cost = {"Bronze": 8000, "Silver": 14000, "Gold": 22000, "Platinum": 32000}
bmi_cost = {"Normal": 0, "Underweight": 1500, "Overweight": 3500, "Obese": 6500}
smoke_cost = {"No Smoking": 0, "Occasional": 4000, "Regular": 9000}
medical_cost = {
    "No Disease": 0, "Diabetes": 5000, "High Blood Pressure": 4000,
    "Heart Disease": 12000, "Asthma": 3000, "Multiple Conditions": 15000
}

cost = (
    5000
    + data["Age"] * 350
    + data["Number of Dependants"] * 1200
    + data["Income in Lakhs"] * 100
    + data["Genetical Risk"] * 1800
    + data["Insurance Plan"].map(plan_cost)
    + data["BMI Category"].map(bmi_cost)
    + data["Smoking Status"].map(smoke_cost)
    + data["Medical History"].map(medical_cost)
    + np.random.normal(0, 1500, n)
)

data["Annual Insurance Cost"] = np.maximum(cost, 3000).round(2)

Path("dataset").mkdir(exist_ok=True)
data.to_csv("dataset/health_insurance_synthetic.csv", index=False)

print("Dataset created successfully!")
print("Total records:", len(data))
print(data.head())
