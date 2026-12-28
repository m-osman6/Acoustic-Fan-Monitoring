import pandas as pd
import joblib

from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

home = Path.home()

# Load dataset
data = pd.read_csv(home / "fan_real_features.csv")

runs = pd.read_csv(home / "real_training_runs.csv")

# Use the same training and testing recordings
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

# Create KNN model
knn = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5))
])

# Train KNN
knn.fit(X_train, y_train)

knn_predictions = knn.predict(X_test)

knn_accuracy = accuracy_score(
    y_test, knn_predictions
)

# Load Random Forest
rf = joblib.load(home / "random_forest_real.pkl")

rf_predictions = rf.predict(X_test)

rf_accuracy = accuracy_score(
    y_test, rf_predictions
)

# Display results
print("=" * 60)
print("KNN VS RANDOM FOREST")
print("=" * 60)

print("Training recordings:", train["recording"].nunique())
print("Testing recordings:", test["recording"].nunique())

print("Training samples:", len(train))
print("Testing samples:", len(test))

print()

print(f"KNN Accuracy: {knn_accuracy * 100:.2f}%")
print(f"Random Forest Accuracy: {rf_accuracy * 100:.2f}%")

print()
print("KNN CLASSIFICATION REPORT")

print(classification_report(
    y_test, knn_predictions
))

# Save trained KNN model
joblib.dump(knn, home / "knn_real.pkl")

print("KNN model saved successfully")
