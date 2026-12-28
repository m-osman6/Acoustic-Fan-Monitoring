import pandas as pd
import joblib

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

home = Path.home()

data = pd.read_csv(home / "fan_real_features.csv")

runs = pd.read_csv(home / "real_training_runs.csv")

train = data[data["recording"].isin(runs["recording"])]

test = data[~data["recording"].isin(runs["recording"])]

features = [
    "rms",
    "low_energy",
    "mid_energy",
    "high_energy",
    "dominant_frequency"
]

X_train = train[features]
y_train = train["label"]

X_test = test[features]
y_test = test["label"]

logistic = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

logistic.fit(X_train, y_train)

predictions = logistic.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

rf = joblib.load(home / "random_forest_real.pkl")

rf_predictions = rf.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_predictions)

print("=" * 60)
print("LOGISTIC REGRESSION VS RANDOM FOREST")
print("=" * 60)

print("Training recordings:", train["recording"].nunique())
print("Testing recordings:", test["recording"].nunique())

print("Training samples:", len(train))
print("Testing samples:", len(test))

print()

print(f"Logistic Regression Accuracy: {accuracy * 100:.2f}%")
print(f"Random Forest Accuracy: {rf_accuracy * 100:.2f}%")

print()
print("LOGISTIC REGRESSION CLASSIFICATION REPORT")

print(classification_report(y_test, predictions))

joblib.dump(logistic, home / "logistic_real.pkl")

print("Logistic Regression model saved successfully")
