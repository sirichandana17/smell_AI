
import numpy as np

SENSOR_NAMES = [
    "Alcohol",
    "Aldehyde",
    "Ketone",
    "Terpene",
    "Ester",
    "Phenol",
    "Smoke",
    "Humidity"
]

# Simulated response profiles for each smell
SENSOR_PROFILES = {
    "coffee":     [0.35, 0.85, 0.75, 0.10, 0.45, 0.80, 0.65],
    "vanilla":    [0.30, 0.75, 0.20, 0.10, 0.65, 0.70, 0.15],
    "mint":       [0.25, 0.10, 0.15, 0.95, 0.35, 0.10, 0.05],
    "lemon":      [0.20, 0.75, 0.15, 0.85, 0.30, 0.05, 0.02],
    "banana":     [0.75, 0.20, 0.65, 0.10, 0.95, 0.05, 0.02],
    "wood_smoke": [0.15, 0.35, 0.20, 0.05, 0.10, 0.95, 0.95]
}


def simulate_sensor_reading(sample_key, humidity=None, rng=None):
    """Generate one simulated electronic-nose reading."""

    if sample_key not in SENSOR_PROFILES:
        raise ValueError(f"Unknown sample: {sample_key}")

    if rng is None:
        rng = np.random.default_rng()

    if humidity is None:
        humidity = rng.uniform(0.35, 0.75)

    # Generate seven chemical sensor responses
    readings = np.array(
        SENSOR_PROFILES[sample_key],
        dtype=float
    )

    # Add realistic measurement variation
    readings += rng.normal(0, 0.045, size=7)

    # Simulate humidity influence on sensor responses
    humidity_effect = (humidity - 0.5) * 0.08
    readings += humidity_effect

    # Keep sensor values within normalized range
    readings = np.clip(readings, 0, 1)

    return np.append(readings, humidity)


def simulate_multiple_readings(sample_key, count=200):
    """Generate multiple readings for training."""

    rng = np.random.default_rng()

    return np.array([
        simulate_sensor_reading(sample_key, rng=rng)
        for _ in range(count)
    ])
