"""
generate_dataset.py
--------------------
Generates a SYNTHETIC / DEMO dataset for the Smart Borewell
Prediction System.

IMPORTANT:
This is not measured groundwater-survey data. Labels are generated
from simplified educational assumptions and random noise. The model
must not be treated as a validated drilling decision tool.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N_ROWS = 800

# Approximate demonstration coordinates in India.
latitude = np.random.uniform(15.0, 21.0, N_ROWS)
longitude = np.random.uniform(73.0, 80.0, N_ROWS)

# Environmental and terrain features.
rainfall = np.clip(np.random.normal(900, 300, N_ROWS), 200, 2000)
elevation = np.clip(np.random.normal(450, 200, N_ROWS), 10, 1200)
slope = np.clip(np.random.exponential(scale=5, size=N_ROWS), 0, 35)

soil_types = ["Sandy", "Loamy", "Clayey", "Rocky"]
soil_weights = [0.30, 0.35, 0.20, 0.15]
soil_type = np.random.choice(soil_types, size=N_ROWS, p=soil_weights)

# Soil permeability is a separate categorical input.
permeability_levels = ["Low", "Medium", "High"]
permeability_weights = [0.25, 0.50, 0.25]
soil_permeability = np.random.choice(
    permeability_levels, size=N_ROWS, p=permeability_weights
)

land_uses = ["Agricultural", "Forest", "Barren", "Urban"]
land_use_weights = [0.45, 0.20, 0.20, 0.15]
land_use = np.random.choice(land_uses, size=N_ROWS, p=land_use_weights)

# Simplified domain-assumption scores for the synthetic target.
soil_score_map = {
    "Sandy": 0.55,
    "Loamy": 0.90,
    "Clayey": 0.35,
    "Rocky": 0.20
}
permeability_score_map = {
    "Low": 0.25,
    "Medium": 0.60,
    "High": 0.85
}
land_use_score_map = {
    "Agricultural": 0.80,
    "Forest": 0.70,
    "Barren": 0.40,
    "Urban": 0.20
}

soil_score = np.array([soil_score_map[value] for value in soil_type])
permeability_score = np.array(
    [permeability_score_map[value] for value in soil_permeability]
)
land_use_score = np.array([land_use_score_map[value] for value in land_use])


def normalize(values, invert=False):
    values = np.asarray(values, dtype=float)
    span = values.max() - values.min()
    normalized = (values - values.min()) / span if span else np.zeros_like(values)
    return 1 - normalized if invert else normalized


rainfall_n = normalize(rainfall)
elevation_n = normalize(elevation, invert=True)
slope_n = normalize(slope, invert=True)

# Weights are illustrative assumptions, not scientifically calibrated.
weights = {
    "rainfall": 0.25,
    "soil": 0.15,
    "permeability": 0.30,
    "slope": 0.12,
    "land_use": 0.10,
    "elevation": 0.08,
}

raw_score = (
    weights["rainfall"] * rainfall_n
    + weights["soil"] * soil_score
    + weights["permeability"] * permeability_score
    + weights["slope"] * slope_n
    + weights["land_use"] * land_use_score
    + weights["elevation"] * elevation_n
)

noise = np.random.normal(0, 0.08, N_ROWS)
final_score = np.clip(raw_score + noise, 0, 1)


def classify(score):
    if score < 0.48:
        return "Low"
    if score < 0.60:
        return "Medium"
    return "High"


borewell_suitability = [classify(score) for score in final_score]

df = pd.DataFrame({
    "latitude": np.round(latitude, 4),
    "longitude": np.round(longitude, 4),
    "rainfall": np.round(rainfall, 1),
    "soil_type": soil_type,
    "elevation": np.round(elevation, 1),
    "slope": np.round(slope, 2),
    "soil_permeability": soil_permeability,
    "land_use": land_use,
    "borewell_suitability": borewell_suitability,
})

df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("data/borewell_dataset.csv", index=False)

print("Synthetic demonstration dataset generated: data/borewell_dataset.csv")
print("Dataset shape:", df.shape)
print(df["borewell_suitability"].value_counts())
