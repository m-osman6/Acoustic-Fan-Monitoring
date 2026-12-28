import pandas as pd

from pathlib import Path

home = Path.home()

data = pd.read_csv(
    home / "hybrid_system_results.csv"
)

print("\nSTATUS BY CONDITION")

print(pd.crosstab(
    data["condition"],
    data["status"]
))

print("\nSTATUS BY FAN MODE")

print(pd.crosstab(
    data["actual_mode"],
    data["status"]
))

print("\nNOISE WARNINGS BY MODE")

print(pd.crosstab(
    [data["condition"], data["actual_mode"]],
    data["noise_detected"]
))

data["reason"] = "CONFIRMED"

data.loc[
    data["status"] == "CONFIRMING",
    "reason"
] = "WAITING FOR CONFIRMATION"

data.loc[
    (data["status"] == "UNCERTAIN") &
    (data["noise_detected"] == False),
    "reason"
] = "FREQUENCY VERIFICATION FAILED"

data.loc[
    data["noise_detected"] == True,
    "reason"
] = "NOISE THRESHOLD EXCEEDED"

print("\nPRIMARY REASONS FOR REJECTED PREDICTIONS")

print(pd.crosstab(
    data["condition"],
    data["reason"]
).to_string())

print("\nREJECTION REASONS BY FAN MODE")

print(pd.crosstab(
    data["actual_mode"],
    data["reason"]
).to_string())
