import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

home = Path.home()

# Load existing dataset

data = pd.read_csv(
    home / "fan_real_features.csv"
)

runs = pd.read_csv(
    home / "real_training_runs.csv"
)

features = [
    "rms",
    "low_energy",
    "mid_energy",
    "high_energy",
    "dominant_frequency"
]

# Use the same recording-level split as Random Forest

training = data[
    data["recording"].isin(runs["recording"])
]

testing = data[
    ~data["recording"].isin(runs["recording"])
]

X_train = training[features]
y_train = training["label"]

X_test = testing[features]
y_test = testing["label"]

# Create SVM model

svm_model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        probability=True,
        random_state=42
    ))
])

# Train SVM

svm_model.fit(X_train, y_train)

# Test SVM

svm_predictions = svm_model.predict(X_test)

svm_accuracy = accuracy_score(
    y_test,
    svm_predictions
)

# Load existing Random Forest

rf_model = joblib.load(
    home / "random_forest_real.pkl"
)

rf_predictions = rf_model.predict(X_test)

rf_accuracy = accuracy_score(
    y_test,
    rf_predictions
)

# Display results

print("=" * 60)
print("SVM VS RANDOM FOREST")
print("=" * 60)

print("Training recordings:",
      training["recording"].nunique())

print("Testing recordings:",
      testing["recording"].nunique())

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print()

print(f"SVM Accuracy: {svm_accuracy * 100:.2f}%")
print(f"Random Forest Accuracy: {rf_accuracy * 100:.2f}%")

print()

print("SVM CLASSIFICATION REPORT")

print(classification_report(
    y_test,
    svm_predictions,
    zero_division=0
))

# Save trained SVM

joblib.dump(
    svm_model,
    home / "svm_real.pkl"
)

print("SVM model saved successfully")

# Generate confusion matrices

labels = ["OFF", "LOW", "MEDIUM", "HIGH"]

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5)
)

ConfusionMatrixDisplay.from_predictions(
    y_test,
    svm_predictions,
    labels=labels,
    cmap="Blues",
    ax=axes[0]
)

axes[0].set_title("SVM Confusion Matrix")

ConfusionMatrixDisplay.from_predictions(
    y_test,
    rf_predictions,
    labels=labels,
    cmap="Greens",
    ax=axes[1]
)

axes[1].set_title("Random Forest Confusion Matrix")

plt.tight_layout()

plt.savefig(
    home / "svm_vs_random_forest.png",
    dpi=300
)

plt.show()
