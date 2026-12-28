
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay

# Load the dataset
data = pd.read_csv(Path.home() / "fan_features.csv")

# Select the five audio features
features = [
    "rms",
    "low_energy",
    "mid_energy",
    "high_energy",
    "dominant_frequency"
]

X = data[features]
y = data["label"]

# Create the decision tree
model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

# Train the model
model.fit(X, y)

# Preliminary predictions
predictions = model.predict(X)

# Calculate training accuracy
accuracy = accuracy_score(y, predictions)

print("Decision Tree Classifier")
print("------------------------")
print("Training samples:", len(X))
print("Training accuracy:", round(accuracy * 100, 2), "%")

print(classification_report(
    y, predictions, zero_division=0
))

# Save the trained model
joblib.dump(
    model,
    Path.home() / "decision_tree_model.pkl"
)

# Create confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y,
    predictions,
    labels=["LOW", "MEDIUM", "HIGH"],
    cmap="Blues"
)

plt.title("Decision Tree - Training Confusion Matrix")
plt.tight_layout()

plt.savefig(
    Path.home() / "decision_tree_confusion_matrix.png"
)

# Visualise the decision tree
plt.figure(figsize=(20, 10))

plot_tree(
    model,
    feature_names=features,
    class_names=model.classes_,
    filled=True,
    rounded=True,
    fontsize=8
)

plt.title("Fan Speed Decision Tree")
plt.tight_layout()

plt.savefig(
    Path.home() / "decision_tree_structure.png",
    dpi=200
)

plt.show()
