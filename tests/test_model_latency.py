import pandas as pd
import numpy as np
import joblib
import time

from pathlib import Path

home = Path.home()

data = pd.read_csv(
    home / "unseen_predictions.csv"
)

features = [
    "rms",
    "low_energy",
    "mid_energy",
    "high_energy",
    "dominant_frequency"
]

X = data[features]

model_files = {
    "Random Forest": "random_forest_real.pkl",
    "Decision Tree": "decision_tree_real.pkl",
    "SVM": "svm_real.pkl",
    "KNN": "knn_real.pkl",
    "Logistic Regression": "logistic_real.pkl"
}

results = []

for name, filename in model_files.items():

    model = joblib.load(home / filename)

    # Warm up model before timing

    for i in range(10):

        model.predict(X.iloc[[0]])

    times = []

    # Measure individual predictions

    for i in range(len(X)):

        sample = X.iloc[[i]]

        start = time.perf_counter()

        model.predict(sample)

        end = time.perf_counter()

        milliseconds = (end - start) * 1000

        times.append(milliseconds)

    average = np.mean(times)

    results.append({
        "Model": name,
        "Average ms": average,
        "Median ms": np.median(times),
        "95th percentile ms": np.percentile(times, 95),
        "Maximum ms": np.max(times)
    })

results = pd.DataFrame(results)

print("=" * 75)
print("MODEL INFERENCE LATENCY TEST")
print("=" * 75)

print("Predictions per model:", len(X))

print(results.to_string(
    index=False,
    float_format=lambda x: f"{x:.3f}"
))

results.to_csv(
    home / "model_latency_results.csv",
    index=False
)

print("\nRESULTS SAVED SUCCESSFULLY")
