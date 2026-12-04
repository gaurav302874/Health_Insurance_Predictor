
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = Path("dataset/health_insurance_synthetic.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

data = pd.read_csv(DATA_PATH)

X = data.drop(columns=["Annual Insurance Cost"])
y = data["Annual Insurance Cost"]

categorical_columns = X.select_dtypes(include=["object"]).columns.tolist()
numeric_columns = X.select_dtypes(exclude=["object"]).columns.tolist()

preprocessor = ColumnTransformer([
    ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
    ("numeric", "passthrough", numeric_columns)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

models = {
    "Random Forest": RandomForestRegressor(n_estimators=150, random_state=42),
    "Extra Trees": ExtraTreesRegressor(n_estimators=150, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42)
}

results = []
best_model = None
best_r2 = float("-inf")

for name, estimator in models.items():
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator)
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2 Score": round(r2, 4)
    })

    if r2 > best_r2:
        best_r2 = r2
        best_model = pipeline

joblib.dump(best_model, MODEL_DIR / "best_model.joblib")

pd.DataFrame(results).to_csv(
    MODEL_DIR / "model_comparison.csv", index=False
)

metrics = {
    "best_model": max(results, key=lambda item: item["R2 Score"])["Model"],
    "metrics": results,
    "data_note": "This project uses synthetic demonstration data. Results do not represent real insurance-market accuracy."
}

with open(MODEL_DIR / "model_metrics.json", "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)

print("Model training completed!")
print(pd.DataFrame(results).to_string(index=False))
print("Best model:", metrics["best_model"])
