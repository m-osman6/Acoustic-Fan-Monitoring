
# Acoustic Fan Monitoring System

## Project Overview

This project investigates acoustic machine monitoring using machine learning on an NVIDIA Jetson Orin Nano.

The system analyses audio captured through a USB webcam microphone to identify four fan operating modes:

- OFF
- LOW
- MEDIUM
- HIGH

The monitoring system combines machine learning with digital signal processing, frequency verification, background noise detection and consecutive prediction confirmation.

## Hardware

- NVIDIA Jetson Orin Nano
- USB FHD webcam with microphone
- Four-mode electric fan
## Arduino Fan Control System

The Arduino controls the fan using an L293D motor driver and Pulse Width Modulation (PWM).

| Operating Mode | PWM Value | LED Indicator |
|---|---:|---|
| OFF | 0 | All LEDs off |
| LOW | 100 | Red |
| MEDIUM | 180 | Yellow |
| HIGH | 255 | Blue |

Three push buttons allow the operator to select the fan speed. A three-second motor shutdown is implemented between running-speed changes.

The Arduino controls the physical fan independently, while the NVIDIA Jetson Orin Nano identifies the operating mode through acoustic signal processing and machine learning.

[View Arduino source code](hardware/fan_controller.ino)

## Software

- Python 3.12
- Ubuntu Linux
- Thonny IDE
- NumPy
- Pandas
- SciPy
- Scikit-learn
- SoundDevice
- Joblib
- Matplotlib

## System Architecture

1. Capture audio through the microphone.
2. Analyse two-second overlapping audio windows.
3. Resample audio to 16,000 Hz.
4. Extract acoustic features.
5. Classify the operating mode using Random Forest.
6. Verify characteristic fan frequencies.
7. Detect excessive background noise.
8. Confirm consecutive predictions.
9. Display operating mode, noise status and prediction confidence.

## Audio Features

| Feature | Description |
|---|---|
| RMS | Overall audio signal strength |
| Low energy | Spectral energy between 20 and 500 Hz |
| Mid energy | Spectral energy between 500 and 2,000 Hz |
| High energy | Spectral energy between 2,000 and 8,000 Hz |
| Dominant frequency | Frequency containing the maximum spectral power |

Welch's method is used to estimate the power spectral density of each audio window.

## Machine Learning Models

Five supervised machine learning models were evaluated:

- Decision Tree
- Random Forest
- Support Vector Machine
- K-Nearest Neighbours
- Logistic Regression

An RMS-only baseline was included to compare machine learning performance against a simpler amplitude-based classification method.

## Dataset

The improved dataset contained 80 genuine audio recordings.

- 20 recordings per operating mode.
- 10 seconds per recording.
- Two-second analysis windows.
- One-second window overlap.
- 720 extracted feature samples.
- 576 training samples.
- 144 testing samples.

The dataset was divided at recording level to prevent overlapping windows from the same recording appearing in both training and testing sets.

A further 40 independent recordings were collected under quiet and noisy conditions, producing 360 additional test windows.

## Experimental Results

| Model | Original Test | Unseen Quiet | Unseen Noisy | Unseen Overall |
|---|---:|---:|---:|---:|
| Random Forest | 100.00% | 81.67% | 72.78% | 77.22% |
| Decision Tree | 100.00% | 81.11% | 58.33% | 69.72% |
| SVM | 98.61% | 68.89% | 41.67% | 55.28% |
| KNN | 97.92% | 75.56% | 50.56% | 63.06% |
| Logistic Regression | 100.00% | 53.89% | 53.33% | 53.61% |
| RMS Baseline | 98.61% | 75.56% | 37.22% | 56.39% |

Random Forest was selected because it achieved the highest accuracy on the independent unseen dataset in both quiet and noisy environments.

## Hybrid System Evaluation

| Metric | Result |
|---|---:|
| Raw Random Forest accuracy | 77.22% |
| Accuracy when confirmed | 95.92% |
| Confirmation coverage | 13.61% |
| Noise warning rate | 44.17% |

The hybrid system produced 47 correct and two incorrect confirmed windows. However, 311 of 360 windows remained unconfirmed.

The confirmation accuracy therefore represents accuracy on confirmed windows only, rather than overall system accuracy.

## Model Inference Latency

| Model | Average Inference Time |
|---|---:|
| Random Forest | 17.194 ms |
| Decision Tree | 1.335 ms |
| SVM | 2.051 ms |
| KNN | 5.009 ms |
| Logistic Regression | 2.230 ms |

These measurements represent model prediction time rather than complete system response time.

## Repository Structure

- `models/` — Model training and comparison scripts.
- `data_collection/` — Independent audio recording script.
- `tests/` — Baseline, robustness and latency evaluation.
- `results/` — Recorded experimental results.
- `live_system/` — Real-time acoustic monitoring program.

## Installation

Create and activate a Python virtual environment, then install the required packages:

```bash
python3 -m venv fan_env
source fan_env/bin/activate
pip install -r requirements.txt
```

## Reproducing the Experiments

The scripts use the user's home directory for datasets, trained models and generated results.

The original input files required include:

- `fan_real_features.csv`
- `fan_unseen_dataset/`

Run `models/train_real_models.py` first to generate the recording-level split and the trained Decision Tree and Random Forest models.

Then train the remaining models using the scripts in the models folder.

Run the evaluation scripts using the corresponding datasets and trained models.

The microphone device index may need changing depending on the hardware configuration.

## Reproducibility Status

The repository includes the available training and evaluation scripts and a summary of the original recorded experimental results.

The reconstructed unseen model evaluation requires verification against the original recordings. The original feature-level prediction CSV is required for the latency benchmark.

The original raw recordings, datasets and saved models are not currently included in this repository.

## Limitations

- Background noise can cause incorrect classifications.
- MEDIUM and HIGH modes can have overlapping acoustic characteristics.
- Frequency verification can reject valid predictions.
- Confirmation coverage decreases significantly in noisy environments.
- Performance may change with microphone position, fan type and room acoustics.
- Extended reliability and resource usage have not been fully evaluated.

## Future Improvements

- Collect more diverse genuine audio recordings.
- Improve background noise rejection.
- Calibrate frequency verification thresholds.
- Improve confirmation coverage while maintaining accuracy.
- Evaluate additional fan types and environments.
- Conduct extended live reliability testing.

## Acknowledgements

AI-assisted tools supported aspects of code development, debugging, technical explanation and experimental analysis. Experimental results and engineering conclusions must be checked against the recorded evidence.
