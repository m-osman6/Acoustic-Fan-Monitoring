import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from scipy.io.wavfile import read
from scipy.signal import welch, resample_poly
from math import gcd
from sklearn.metrics import accuracy_score, confusion_matrix

# =====================================
# SETTINGS
# =====================================

home = Path.home()

dataset = home / "fan_unseen_dataset"

target_rate = 16000

window_duration = 2

hop_duration = 1

labels = ["OFF", "LOW", "MEDIUM", "HIGH"]

conditions = ["QUIET", "NOISY"]

features = [
    "rms",
    "low_energy",
    "mid_energy",
    "high_energy",
    "dominant_frequency"
]

# =====================================
# LOAD TRAINED MODELS
# =====================================

models = {
    "Random Forest": joblib.load(
        home / "random_forest_real.pkl"
    ),

    "Decision Tree": joblib.load(
        home / "decision_tree_real.pkl"
    ),

    "SVM": joblib.load(
        home / "svm_real.pkl"
    ),

    "KNN": joblib.load(
        home / "knn_real.pkl"
    ),

    "Logistic Regression": joblib.load(
        home / "logistic_real.pkl"
    )
}

# =====================================
# LOAD RMS BASELINE
# =====================================

training = pd.read_csv(
    home / "fan_real_features.csv"
)

runs = pd.read_csv(
    home / "real_training_runs.csv"
)

training = training[
    training["recording"].isin(
        runs["recording"]
    )
]

rms_reference = training.groupby(
    "label"
)["rms"].median()

# =====================================
# EXTRACT AUDIO FEATURES
# =====================================

def extract_features(audio, sample_rate):

    audio = audio.astype(np.float64)

    if sample_rate != target_rate:

        g = gcd(sample_rate, target_rate)

        audio = resample_poly(
            audio,
            target_rate // g,
            sample_rate // g
        )

    audio = audio - np.mean(audio)

    rms = np.sqrt(
        np.mean(audio ** 2)
    )

    frequencies, power = welch(
        audio,
        fs=target_rate,
        nperseg=8192
    )

    df = frequencies[1] - frequencies[0]

    low_energy = np.sum(power[
        (frequencies >= 20) &
        (frequencies < 500)
    ]) * df

    mid_energy = np.sum(power[
        (frequencies >= 500) &
        (frequencies < 2000)
    ]) * df

    high_energy = np.sum(power[
        (frequencies >= 2000) &
        (frequencies <= 8000)
    ]) * df

    dominant_frequency = frequencies[
        np.argmax(power)
    ]

    return pd.DataFrame([{
        "rms": rms,
        "low_energy": low_energy,
        "mid_energy": mid_energy,
        "high_energy": high_energy,
        "dominant_frequency": dominant_frequency
    }])[features]

# =====================================
# PROCESS UNSEEN AUDIO RECORDINGS
# =====================================

results = []

recording_count = 0

for condition in conditions:

    for mode in labels:

        folder = dataset / condition / mode

        for filename in sorted(folder.glob("*.wav")):

            print("Processing:", filename.name)

            recording_count += 1

            sample_rate, audio = read(filename)

            # Convert recorded PCM audio to floating point
            if audio.dtype == np.int16:

                audio = audio.astype(np.float64) / 32768.0

            elif audio.dtype in (np.float32, np.float64):

                audio = audio.astype(np.float64)

            else:

                raise ValueError(
                    f"Unsupported WAV format: {filename.name}"
                )

            # Convert stereo audio to mono if necessary
            if audio.ndim > 1:

                audio = np.mean(audio, axis=1)

            window_samples = int(
                sample_rate * window_duration
            )

            hop_samples = int(
                sample_rate * hop_duration
            )

            # Create overlapping two-second windows
            for start in range(
                0,
                len(audio) - window_samples + 1,
                hop_samples
            ):

                window = audio[
                    start:start + window_samples
                ]

                data = extract_features(
                    window,
                    sample_rate
                )

                row = {
                    "recording": filename.name,
                    "condition": condition,
                    "actual_mode": mode,
                    "window_start_seconds": start / sample_rate
                }

                # Predict using every trained model
                for name, model in models.items():

                    prediction = model.predict(data)[0]

                    row[name] = prediction

                # Predict using RMS-only baseline
                rms = data["rms"].iloc[0]

                row["RMS Baseline"] = abs(
                    rms_reference - rms
                ).idxmin()

                results.append(row)

# =====================================
# CREATE RESULTS DATAFRAME
# =====================================

if not results:

    raise RuntimeError(
        "No test windows found. Check the dataset folders."
    )

results = pd.DataFrame(results)

model_names = list(models.keys()) + [
    "RMS Baseline"
]

comparison = []

print("\n" + "=" * 65)
print("UNSEEN DATASET MODEL COMPARISON")
print("=" * 65)

print("Total recordings:", recording_count)

print("Total test windows:", len(results))

# =====================================
# CALCULATE MODEL ACCURACY
# =====================================

quiet = results[
    results["condition"] == "QUIET"
]

noisy = results[
    results["condition"] == "NOISY"
]

if quiet.empty or noisy.empty:

    raise RuntimeError(
        "Both quiet and noisy recordings are required."
    )

for name in model_names:

    quiet_accuracy = accuracy_score(
        quiet["actual_mode"],
        quiet[name]
    ) * 100

    noisy_accuracy = accuracy_score(
        noisy["actual_mode"],
        noisy[name]
    ) * 100

    overall_accuracy = accuracy_score(
        results["actual_mode"],
        results[name]
    ) * 100

    comparison.append({
        "Model": name,
        "Quiet Accuracy": round(quiet_accuracy, 2),
        "Noisy Accuracy": round(noisy_accuracy, 2),
        "Overall Accuracy": round(overall_accuracy, 2)
    })

comparison = pd.DataFrame(comparison)

print("\nMODEL ACCURACY COMPARISON (%)\n")

print(
    comparison.to_string(index=False)
)

# =====================================
# DISPLAY CONFUSION MATRICES
# =====================================

for name in model_names:

    print("\n" + "=" * 65)

    print(name.upper())

    print("=" * 65)

    matrix = confusion_matrix(
        results["actual_mode"],
        results[name],
        labels=labels
    )

    print(pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    ))

# =====================================
# SAVE RESULTS
# =====================================

comparison.to_csv(
    home / "unseen_model_comparison_reconstructed.csv",
    index=False
)

results.to_csv(
    home / "unseen_predictions_reconstructed.csv",
    index=False
)

print("\nRESULTS SAVED SUCCESSFULLY")

print("unseen_model_comparison_reconstructed.csv")

print("unseen_predictions_reconstructed.csv")
