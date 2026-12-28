import numpy as np
import pandas as pd  

from pathlib import Path
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

home = Path.home()

data = pd.read_csv(
    home / "fan_real_features.csv"
)

runs = pd.read_csv(
    home / "real_training_runs.csv"
)

train = data[
    data["recording"].isin(runs["recording"])
]

test = data[
    ~data["recording"].isin(runs["recording"])
]

# Calculate typical RMS for each fan mode
# Using training recordings only

rms_reference = train.groupby("label")["rms"].median()

print("=" * 60)
print("RMS BASELINE TEST")
print("=" * 60)

print("\nRMS reference values:")
print(rms_reference)

predictions = []

# Compare each test sample against
# the RMS reference for every fan mode

for rms in test["rms"]:

    distances = abs(rms_reference - rms)

    prediction = distances.idxmin()

    predictions.append(prediction)

accuracy = accuracy_score(
    test["label"],
    predictions
)

print("\nTraining recordings:",
      train["recording"].nunique())

print("Testing recordings:",
      test["recording"].nunique())

print("Training samples:", len(train))
print("Testing samples:", len(test))

print(f"\nRMS Baseline Accuracy: {accuracy * 100:.2f}%")

print("\nCLASSIFICATION REPORT")

print(classification_report(
    test["label"],
    predictions
))

print("\nCONFUSION MATRIX")

labels = ["OFF", "LOW", "MEDIUM", "HIGH"]

matrix = confusion_matrix(
    test["label"],
    predictions,
    labels=labels
)

print(pd.DataFrame(
    matrix,
    index=labels,
    columns=labels
))
