import sounddevice as sd
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from scipy.signal import welch, resample_poly
from math import gcd
from datetime import datetime

# =====================================
# SETTINGS
# =====================================

home = Path.home()   #Automatically finds your home directory, which is /home/mohamed/ on your Jetson.

device = 24 
sample_rate = int(
    sd.query_devices(device)["default_samplerate"]      # gets default sample rate
) 

target_rate = 16000      
window_duration = 2
confirmation_count = 3
noise_multiplier = 2.0

# Fan frequency signatures                    frequencies we look for
fan_frequencies = {
    "LOW": [35, 285, 875, 1080],
    "MEDIUM": [67, 735, 890],
    "HIGH": [87, 520, 780, 1040]
}

frequency_tolerance = 10
minimum_peak_ratio = 4.0
minimum_matching_peaks = 2

# MEDIUM to HIGH transition
high_minimum_peaks = 1
high_minimum_confidence = 80

# Enhanced OFF protection
off_minimum_peaks = 3
off_minimum_confidence = 90
off_confirmation_count = 5

# =====================================
# LOAD MODEL
# =====================================

model = joblib.load(                                               #laods trained random forest model
    home / "random_forest_real.pkl"
)

training = pd.read_csv(                                                 # loads files containing audios
    home / "fan_real_features.csv"
)

runs = pd.read_csv(                                                         # loads info used for training
    home / "real_training_runs.csv"
)

training = training[                                                        # checks if recordings exist in each file
    training["recording"].isin(runs["recording"])
]

features = [                           # the 5 ai input features
    "rms",
    "low_energy",
    "mid_energy",
    "high_energy",
    "dominant_frequency"
]

normal_limits = training.groupby("label")[                 # calculates using 95th percentile of each operating mode
    ["rms", "mid_energy", "high_energy"]                  # one load rec could make threshold too high
].quantile(0.95) 

# =====================================
# EXTRACT AUDIO FEATURES
# =====================================

def extract_features(audio):                        #makes the audio into 5 numer values used by the ai mod

    audio = audio.astype(np.float64)                                         # better math accuracy

    if sample_rate != target_rate:                                           # checks if sample rate is diff from 16000hz

        g = gcd(sample_rate, target_rate)                                 #resamples

        audio = resample_poly(
            audio,
            target_rate // g,
            sample_rate // g
        )

    audio = audio - np.mean(audio)           # removes dc ofset by calc mean

    rms = np.sqrt(np.mean(audio ** 2))                 # calc rms   ovr recorded sount for every rec
   # backr noise detection    fan mode class
    frequencies, power = welch(                     # div sig into overlapping seg, calc est then comb for more accurate
        audio,
        fs=target_rate,
        nperseg=8192
    )

    df = frequencies[1] - frequencies[0]         #calc freq bins space 1.95

    low_energy = np.sum(power[     # frequency range for low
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

    dominant_frequency = frequencies[            # finds highest power sig and gets it
        np.argmax(power)
    ]

    data = pd.DataFrame([{                             #creates table           
        "rms": rms,
        "low_energy": low_energy,
        "mid_energy": mid_energy,
        "high_energy": high_energy,
        "dominant_frequency": dominant_frequency
    }])[features]

    return data, frequencies, power

# =====================================
# VERIFY FAN FREQUENCIES
# =====================================

def matching_peaks(frequencies, power, mode):    #

    matches = 0

    for target in fan_frequencies[mode]:                    #CHECKS THROUGH EACH MODE

        peak_mask = (                                    #finds every freq 10 between each target
            np.abs(frequencies - target)
            <= frequency_tolerance
        )

        surrounding_mask = (
            (np.abs(frequencies - target) > 15) &         # used to estimate local backroudn noise power
            (np.abs(frequencies - target) <= 35)
        )

        peak_power = np.max(power[peak_mask])             #finds strongest value

        background = np.median(
            power[surrounding_mask]
        ) + 1e-15

        ratio = peak_power / background             #calc how prominents taget is comp to backr

        if ratio >= minimum_peak_ratio:

            matches += 1                        #shows how many matching peaks     

    return matches

# =====================================
# BACKGROUND NOISE DETECTION
# =====================================

def detect_noise(data, mode):                     # checks if nosie exeeds ref values for a mode

    limits = normal_limits.loc[mode]                       # uses 95th percentile for mode

    for feature in [
        "rms", "mid_energy", "high_energy"                       #loops through noise detection
    ]:
#threshold
        minimum = (
            0.0001 if feature == "rms" else 1e-10                
        )
#prevents threshold from becoming small esp in off
        limit = max(
            limits[feature] * noise_multiplier,      #doulble 95 or min thresh
            minimum
        )
#checks if it exeeds limit from data 
        if data[feature].iloc[0] > limit:

            return True

    return False

# =====================================
# LIVE MONITORING SETTINGS
# =====================================

current_mode = None
candidate_mode = None
candidate_count = 0

window_samples = sample_rate * window_duration
hop_samples = sample_rate

# =====================================
# START LIVE MONITORING
# =====================================

try:
#start mic and selects sample rate and stores audio as 32bit point values
    with sd.InputStream(
        device=device,
        samplerate=sample_rate,
        channels=1,
        dtype="float32"
    ) as stream:

        print("=" * 100)
        print("             ACOUSTIC MACHINE MONITORING SYSTEM")
        print("=" * 100)
        print("Hardware: NVIDIA Jetson Orin Nano")
        print("AI Model: Random Forest")
        print("Microphone: Connected")
        print("Frequency Verification: Enabled")
        print("Enhanced OFF Protection: Enabled")
        print("Background Noise Detection: Enabled")
        print("System Status: ONLINE")
        print("=" * 100)
        print()
# records initial 2s adds overflow indicator
        audio, overflow = stream.read(
            window_samples
        )

        while True:

            data, frequencies, power = (          #brings data 
                extract_features(audio[:, 0])        #starts with first mic chan
            )

            # Random Forest prediction

            prediction = model.predict(data)[0]      #send sthe 5 data features to the trained model
#returns predicted                                              uses trained model to make a pred
            confidence = (                     
                np.max(model.predict_proba(data))          #picks highest probx100 to turn into percent
                * 100
            )

            # Check characteristic fan frequencies
#uses dictionary against stored results  runs matchin peaks for low high mid
            scores = {           
                mode: matching_peaks(
                    frequencies, power, mode
                )
                for mode in fan_frequencies
            }
#returns true if 1 cond is sat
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

            elif current_mode == "OFF":       #checks if last mode was med and if pred is high
#2 conditions must be met 80+ and a high peak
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
#every other prediction requires 2 peaks
                verified = (
                    scores[prediction]
                    >= minimum_matching_peaks
                )

            # =====================================
            # BACKGROUND NOISE PROTECTION
            # =====================================

            noisy = detect_noise(   #checks if noise exeeds thresh for pred mode
                data, prediction
            )

            if not fan_detected:
# checks the off noise thresh
                noisy = noisy or detect_noise(
                    data, "OFF"
                )

            # =====================================
            # CONFIRM FAN MODE
            # =====================================

            if verified and not noisy and not overflow:
#3 conditions must be met fora pred to count for a fan change
                if prediction == candidate_mode:

                    candidate_count += 1
#increase confo counter if pred matches
                else:

                    candidate_mode = prediction
                    candidate_count = 1
#restart at 1 if pred is diff
                if candidate_count >= required_confirmations:    #check if 3 pred have occured

                    if current_mode != candidate_mode:      #checks if candidate is diff to existing mode

                        current_mode = candidate_mode    

                        print()
                        print("-" * 100)
                        print(
                            "ALERT: FAN CHANGED TO",
                            current_mode
                        )
                        print("-" * 100)

            else:
#remains unchanged if exess noise or over flow - it resets cand counter
                candidate_count = 0
                candidate_mode = None

            # =====================================
            # NOISE STATUS
            # =====================================

            if noisy:

                noise_status = "TOO MUCH NOISE"   # converts boolean to readable

            else:

                noise_status = "NORMAL"

            # =====================================
            # RELIABILITY STATUS
            # =====================================
#checks in order
            if overflow:

                reliability = "AUDIO OVERFLOW"

            elif noisy or not verified:

                reliability = "UNCERTAIN"

            elif current_mode != prediction:

                reliability = "CONFIRMING"

            else:

                reliability = "CONFIRMED"

            # =====================================
            # CLEAN MONITOR OUTPUT
            # =====================================

            timestamp = datetime.now().strftime(
                "%H:%M:%S"
            )

            print(
                f"[{timestamp}] | "
                f"Fan Mode: {prediction:<6} | "
                f"Noise: {noise_status:<14} | "
                f"Status: {reliability:<14} | "
                f"Confidence: {confidence:5.1f}%",
                flush=True
            )

            # =====================================
            # READ NEXT SECOND OF AUDIO
            # =====================================
#reads another second = 2s
            new_audio, overflow = stream.read(
                hop_samples
            )

            if overflow:

                print("Warning: Audio overflow")

            # Maintain overlapping audio windows
#creates next 2s removes prev 1s adds new 1s and connects them and overlaps
            audio = np.concatenate(
                (audio[hop_samples:], new_audio),
                axis=0
            )

except KeyboardInterrupt:

    print()
    print("=" * 100)
    print("MONITORING STOPPED")
    print("=" * 100)
