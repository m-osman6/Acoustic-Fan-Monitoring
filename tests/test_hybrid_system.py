import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from scipy.io.wavfile import read
from scipy.signal import welch, resample_poly
from math import gcd

# =====================================
# SETTINGS
# =====================================

home = Path.home()

dataset = home / "fan_unseen_dataset"

target_rate = 16000

confirmation_count = 3
noise_multiplier = 2.0

fan_frequencies = {
    "LOW": [35, 285, 875, 1080],
    "MEDIUM": [67, 735, 890],
    "HIGH": [87, 520, 780, 1040]
}

frequency_tolerance = 10
minimum_peak_ratio = 4.0
minimum_matching_peaks = 2

high_minimum_peaks = 1
high_minimum_confidence = 80

off_minimum_peaks = 3
off_minimum_confidence = 90
off_confirmation_count = 5

labels = ["OFF", "LOW", "MEDIUM", "HIGH"]

features = [
    "rms",
    "low_energy",
    "mid_energy",
    "high_energy",
    "dominant_frequency"
]

# =====================================
# LOAD MODEL AND TRAINING DATA
# =====================================

model = joblib.load(
    home / "random_forest_real.pkl"
)

training = pd.read_csv(
    home / "fan_real_features.csv"
)

runs = pd.read_csv(
    home / "real_training_runs.csv"
)

training = training[
    training["recording"].isin(runs["recording"])
]

normal_limits = training.groupby("label")[
    ["rms", "mid_energy", "high_energy"]
].quantile(0.95)

# =====================================
# EXTRACT FEATURES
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

    rms = np.sqrt(np.mean(audio ** 2))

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

    data = pd.DataFrame([{
        "rms": rms,
        "low_energy": low_energy,
        "mid_energy": mid_energy,
        "high_energy": high_energy,
        "dominant_frequency": dominant_frequency
    }])[features]

    return data, frequencies, power

# =====================================
# FREQUENCY VERIFICATION
# =====================================

def matching_peaks(frequencies, power, mode):

    matches = 0

    for target in fan_frequencies[mode]:

        peak_mask = (
            np.abs(frequencies - target)
            <= frequency_tolerance
        )

        surrounding_mask = (
            (np.abs(frequencies - target) > 15) &
            (np.abs(frequencies - target) <= 35)
        )

        peak_power = np.max(power[peak_mask])

        background = np.median(
            power[surrounding_mask]
        ) + 1e-15

        ratio = peak_power / background

        if ratio >= minimum_peak_ratio:

            matches += 1

    return matches

# =====================================
# BACKGROUND NOISE DETECTION
# =====================================

def detect_noise(data, mode):

    limits = normal_limits.loc[mode]

    for feature in [
        "rms", "mid_energy", "high_energy"
    ]:

        minimum = (
            0.0001 if feature == "rms" else 1e-10
        )

        limit = max(
            limits[feature] * noise_multiplier,
            minimum
        )

        if data[feature].iloc[0] > limit:

            return True

    return False

# =====================================
# TEST UNSEEN AUDIO RECORDINGS
# =====================================

results = []

for condition in ["QUIET", "NOISY"]:

    for actual_mode in labels:

        folder = dataset / condition / actual_mode

        files = sorted(folder.glob("*.wav"))

        if len(files) != 5:

            raise ValueError(
                f"Expected 5 recordings in {folder}"
            )

        for file in files:

            sample_rate, audio = read(file)

            if audio.dtype == np.int16:

                audio = audio.astype(
                    np.float64
                ) / 32768.0

            else:

                audio = audio.astype(np.float64)

            if audio.ndim > 1:

                audio = audio[:, 0]

            # Reset system for each independent recording

            current_mode = None
            candidate_mode = None
            candidate_count = 0

            window_samples = sample_rate * 2
            hop_samples = sample_rate

            print("Testing:", file.name)

            for start in range(
                0,
                len(audio) - window_samples + 1,
                hop_samples
            ):

                window = audio[
                    start:start + window_samples
                ]

                data, frequencies, power = extract_features(
                    window, sample_rate
                )

                prediction = model.predict(data)[0]

                confidence = (
                    np.max(model.predict_proba(data))
                    * 100
                )

                scores = {
                    mode: matching_peaks(
                        frequencies, power, mode
                    )
                    for mode in fan_frequencies
                }

                fan_detected = any(
                    score >= minimum_matching_peaks
                    for score in scores.values()
                )

                required_confirmations = confirmation_count

                # =====================================
                # VERIFY OPERATING MODE
                # =====================================

                if prediction == "OFF":

                    verified = not fan_detected

                elif current_mode == "OFF":

                    verified = (
                        scores[prediction] >= off_minimum_peaks
                        and confidence >= off_minimum_confidence
                    )

                    required_confirmations = (
                        off_confirmation_count
                    )

                elif (
                    current_mode == "MEDIUM"
                    and prediction == "HIGH"
                ):

                    verified = (
                        scores["HIGH"] >= high_minimum_peaks
                        and confidence >= high_minimum_confidence
                    )

                else:

                    verified = (
                        scores[prediction]
                        >= minimum_matching_peaks
                    )

                # =====================================
                # CHECK NOISE
                # =====================================

                noisy = detect_noise(
                    data, prediction
                )

                if not fan_detected:

                    noisy = noisy or detect_noise(
                        data, "OFF"
                    )

                # =====================================
                # CONFIRM MODE
                # =====================================

                if verified and not noisy:

                    if prediction == candidate_mode:

                        candidate_count += 1

                    else:

                        candidate_mode = prediction
                        candidate_count = 1

                    if candidate_count >= required_confirmations:

                        current_mode = candidate_mode

                else:

                    candidate_count = 0
                    candidate_mode = None

                # =====================================
                # CHECK RELIABILITY
                # =====================================

                if noisy or not verified:

                    status = "UNCERTAIN"

                elif current_mode != prediction:

                    status = "CONFIRMING"

                else:

                    status = "CONFIRMED"

                confirmed = (
                    current_mode or "UNKNOWN"
                )

                # Save results for each audio window

                results.append({
                    "recording": file.name,
                    "condition": condition,
                    "actual_mode": actual_mode,
                    "raw_prediction": prediction,
                    "last_confirmed_mode": confirmed,
                    "confidence": confidence,
                    "noise_detected": noisy,
                    "status": status,
                    "window_end_seconds":
                        (start + window_samples) / sample_rate
                })

# =====================================
# CALCULATE RESULTS
# =====================================

results = pd.DataFrame(results)

print("\n" + "=" * 65)
print("HYBRID SYSTEM EVALUATION")
print("=" * 65)

for condition in ["QUIET", "NOISY", "OVERALL"]:

    if condition == "OVERALL":

        group = results

    else:

        group = results[
            results["condition"] == condition
        ]

    raw_accuracy = (
        group["raw_prediction"]
        == group["actual_mode"]
    ).mean() * 100

    confirmed = group[
        group["status"] == "CONFIRMED"
    ]

    coverage = len(confirmed) / len(group) * 100

    correct_confirmed = (
        confirmed["last_confirmed_mode"]
        == confirmed["actual_mode"]
    ).sum()

    incorrect_confirmed = (
        len(confirmed) - correct_confirmed
    )

    if len(confirmed) > 0:

        confirmed_accuracy = (
            correct_confirmed / len(confirmed)
        ) * 100

    else:

        confirmed_accuracy = float("nan")

    noise_rate = (
        group["noise_detected"].mean() * 100
    )

    last_mode_accuracy = (
        group["last_confirmed_mode"]
        == group["actual_mode"]
    ).mean() * 100

    print("\nCONDITION:", condition)
    print("-" * 65)

    print("Total windows:", len(group))

    print(f"Raw Random Forest Accuracy: {raw_accuracy:.2f}%")

    print(f"Last Confirmed Mode Accuracy: {last_mode_accuracy:.2f}%")

    print(f"Accuracy When Confirmed: {confirmed_accuracy:.2f}%")

    print(f"Confirmation Coverage: {coverage:.2f}%")

    print("Correct Confirmations:", correct_confirmed)

    print("Incorrect Confirmations:", incorrect_confirmed)

    print("Unconfirmed Windows:", len(group) - len(confirmed))

    print(f"Noise Warning Rate: {noise_rate:.2f}%")

# =====================================
# SAVE RESULTS
# =====================================

results.to_csv(
    home / "hybrid_system_results.csv",
    index=False
)

print("\nRESULTS SAVED SUCCESSFULLY")
