
import json
import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from sensor import simulate_multiple_readings, SENSOR_NAMES

# Load sample definitions
with open("samples.json", "r", encoding="utf-8") as file:
    samples = json.load(file)

X = []
y = []

print("Generating simulated sensor readings...")

for sample_key in samples:
    readings = simulate_multiple_readings(
        sample_key,
        count=200
    )

    X.extend(readings)
    y.extend([sample_key] * len(readings))

X = np.array(X)
y = np.array(y)

print("Total readings:", len(X))
print("Sensor channels:", len(SENSOR_NAMES))

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining electronic nose...")

model = RandomForestClassifier(
    n_estimators=150,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nELECTRONIC NOSE TRAINING COMPLETE")
print(f"Accuracy: {accuracy:.2%}")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save model
joblib.dump(
    {
        "model": model,
        "sensor_names": SENSOR_NAMES,
        "classes": list(model.classes_)
    },
    "nose_model.joblib"
)

print("Saved: nose_model.joblib")
