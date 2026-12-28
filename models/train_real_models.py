
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

home = Path.home()

# Load genuine audio features
data = pd.read_csv(home / "fan_real_features.csv")

labels = ["OFF", "LOW", "MEDIUM", "HIGH"]

features = [
    "rms",
    "low_energy",
    "mid_energy",
    "high_energy",
    "dominant_frequency"
]

# Create recording-level dataset
recordings = data[
    ["recording", "label"]
].drop_duplicates()

# Split by complete recordings
train_runs, test_runs = train_test_split(
    recordings,
    test_size=0.2,
    random_state=42,
    stratify=recordings["label"]
)

train = data[
    data["recording"].isin(train_runs["recording"])
].copy()

test = data[
    data["recording"].isin(test_runs["recording"])
].copy()

# Check for data leakage
assert not set(train["recording"]).intersection(
    set(test["recording"])
)

X_train = train[features]
y_train = train["label"]

X_test = test[features]
y_test = test["label"]

print("DATASET INFORMATION")
print("-----------------------")
print("Total audio windows:", len(data))
print("Training recordings:", len(train_runs))
print("Testing recordings:", len(test_runs))
print("Training windows:", len(train))
print("Testing windows:", len(test))

# Calibrate amplitude baseline using training data
centres = train.groupby("label")["rms"].median()
centres = centres.reindex(labels).sort_values()

thresholds = (
    centres.values[:-1] + centres.values[1:]
) / 2

baseline_labels = centres.index.to_numpy()

def amplitude_predict(values):
    indices = np.digitize(values, thresholds)
    return baseline_labels[indices]

# Decision tree
tree = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

tree.fit(X_train, y_train)

# Random forest
forest = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

forest.fit(X_train, y_train)

# Predictions on held-out recordings
predictions = {
    "Amplitude Baseline": amplitude_predict(
        test["rms"]
    ),
    "Decision Tree": tree.predict(X_test),
    "Random Forest": forest.predict(X_test)
}

scores = {}

# Evaluate all three methods
for name, prediction in predictions.items():

    accuracy = accuracy_score(
        y_test, prediction
    ) * 100

    scores[name] = accuracy

    print("\n======================")
    print(name)
    print("======================")

    print("Testing accuracy:",
          round(accuracy, 2), "%")

    print(classification_report(
        y_test,
        prediction,
        labels=labels,
        zero_division=0
    ))

    test[name] = prediction

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        prediction,
        labels=labels,
        cmap="Blues"
    )

    plt.title(name + " - Genuine Audio Test")
    plt.tight_layout()

    filename = (
        name.lower().replace(" ", "_")
        + "_real_test.png"
    )

    plt.savefig(home / filename, dpi=200)

# Save improved models
joblib.dump(
    tree,
    home / "decision_tree_real.pkl"
)

joblib.dump(
    forest,
    home / "random_forest_real.pkl"
)

joblib.dump(
    {
        "thresholds": thresholds,
        "labels": baseline_labels
    },
    home / "amplitude_baseline_real.pkl"
)

# Save predictions and recording splits
test.to_csv(
    home / "real_test_results.csv",
    index=False
)

train_runs.to_csv(
    home / "real_training_runs.csv",
    index=False
)

test_runs.to_csv(
    home / "real_testing_runs.csv",
    index=False
)

# Model comparison graph
plt.figure(figsize=(9, 5))

bars = plt.bar(
    scores.keys(),
    scores.values(),
    color=["grey", "steelblue", "green"]
)

plt.bar_label(bars, fmt="%.2f%%")
plt.ylabel("Testing Accuracy (%)")
plt.title("Genuine Audio Model Comparison")
plt.ylim(0, 110)
plt.tight_layout()

plt.savefig(
    home / "real_model_comparison.png",
    dpi=200
)

# Feature importance graph
plt.figure(figsize=(9, 5))

plt.barh(
    features,
    forest.feature_importances_,
    color="steelblue"
)

plt.xlabel("Feature Importance")
plt.title("Improved Random Forest Feature Importance")
plt.tight_layout()

plt.savefig(
    home / "real_feature_importance.png",
    dpi=200
)

print("\nFINAL MODEL RESULTS")
print("----------------------")

for name, accuracy in scores.items():
    print(name, ":", round(accuracy, 2), "%")

print("\nAll models saved successfully!")

plt.show()
