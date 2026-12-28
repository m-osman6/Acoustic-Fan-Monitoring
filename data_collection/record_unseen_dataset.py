import sounddevice as sd
import numpy as np

from scipy.io.wavfile import write
from pathlib import Path

home = Path.home()

device = 24

sample_rate = int(
    sd.query_devices(device)["default_samplerate"]
)

duration = 10
samples_per_mode = 5

dataset = home / "fan_unseen_dataset"

modes = ["OFF", "LOW", "MEDIUM", "HIGH"]

conditions = ["QUIET", "NOISY"]

print("=" * 60)
print("UNSEEN FAN DATASET RECORDING")
print("=" * 60)

print("Microphone:", sd.query_devices(device)["name"])
print("Sample rate:", sample_rate)
print("Recording duration:", duration, "seconds")

for condition in conditions:

    for mode in modes:

        folder = dataset / condition / mode

        folder.mkdir(parents=True, exist_ok=True)

        for i in range(1, samples_per_mode + 1):

            filename = folder / f"{mode}_{condition}_{i:02d}.wav"

            if filename.exists():

                print("Already recorded:", filename.name)
                continue

            print("\n" + "=" * 60)
            print("Fan mode:", mode)
            print("Condition:", condition)
            print("Recording:", i, "of", samples_per_mode)

            while True:

                input("Press ENTER when ready...")

                print("RECORDING FOR 10 SECONDS...", flush=True)

                with sd.InputStream(
                    device=device,
                    samplerate=sample_rate,
                    channels=1,
                    dtype="float32"
                ) as stream:

                    audio, overflow = stream.read(
                        sample_rate * duration
                    )

                if overflow:

                    print("Audio overflow. Please repeat.")
                    continue

                audio = np.clip(audio, -1, 1)

                audio = (audio * 32767).astype(np.int16)

                write(filename, sample_rate, audio)

                print("SAVED:", filename.name)

                break

print("\n" + "=" * 60)
print("DATASET RECORDING COMPLETE")
print("Total recordings:", len(list(dataset.rglob("*.wav"))))
print("Saved to:", dataset)
print("=" * 60)
