import os
import json
import requests
import joblib
import numpy as np
import pandas as pd

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

# Dataset from the OpenPOM project
DATA_URL = (
    "https://raw.githubusercontent.com/ARY2260/openpom/main/"
    "openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv"
)

DATA_FILE = "openpom_dataset.csv"
MODEL_FILE = "smell_model.joblib"
METRICS_FILE = "smell_metrics.json"

FINGERPRINT_SIZE = 1024
RADIUS = 2

generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=RADIUS,
    fpSize=FINGERPRINT_SIZE
)


def download_dataset():
    """Download the OpenPOM molecular odor dataset."""

    if os.path.exists(DATA_FILE):
        print("Dataset already downloaded.")
        return

    print("Downloading OpenPOM dataset...")

    response = requests.get(DATA_URL, timeout=60)
    response.raise_for_status()

    with open(DATA_FILE, "wb") as file:
        file.write(response.content)

    print("Dataset downloaded successfully.")


def molecule_fingerprint(smiles):
    """Convert a SMILES string into a molecular fingerprint."""

    molecule = Chem.MolFromSmiles(str(smiles))

    if molecule is None:
        return np.zeros(FINGERPRINT_SIZE, dtype=np.uint8)

    fingerprint = generator.GetFingerprint(molecule)

    array = np.zeros(FINGERPRINT_SIZE, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fingerprint, array)

    return array


def load_dataset():
    """Load molecules and their 138 odor labels."""

    download_dataset()

    print("Reading molecular dataset...")

    df = pd.read_csv(DATA_FILE)

    smiles_column = "nonStereoSMILES"

    if smiles_column not in df.columns:
        raise ValueError("SMILES column not found in dataset.")

    label_columns = [
        column for column in df.columns
        if column not in ["nonStereoSMILES", "descriptors"]
    ]

    print("Molecules:", len(df))
    print("Odor descriptors:", len(label_columns))

    X = np.array([
        molecule_fingerprint(smiles)
        for smiles in df[smiles_column]
    ])

    y = df[label_columns].fillna(0).astype(np.uint8).values

    return X, y, label_columns


def train_model():
    """Train and evaluate the molecular smell prediction model."""

    print("\nLoading OpenPOM dataset...")

    X, y, label_columns = load_dataset()

    print("\nPreparing training and testing data...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print("Training molecules:", len(X_train))
    print("Testing molecules:", len(X_test))

    print("\nTraining Random Forest model...")

    model = RandomForestClassifier(
        n_estimators=120,
        max_features="sqrt",
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    print("\nEvaluating model...")

    probabilities = model.predict_proba(X_test)

    scores = []

    for index, label in enumerate(label_columns):
        if len(model.classes_[index]) < 2:
            continue

        if len(np.unique(y_test[:, index])) < 2:
            continue

        positive_index = list(model.classes_[index]).index(1)

        prediction = probabilities[index][:, positive_index]

        score = roc_auc_score(
            y_test[:, index],
            prediction
        )

        scores.append(score)

    mean_auc = float(np.mean(scores)) if scores else 0.0

    print(f"\nMean ROC-AUC: {mean_auc:.4f}")
    print(f"Evaluated descriptors: {len(scores)}")

    print("\nSaving trained model...")

    joblib.dump(
        {
            "model": model,
            "labels": label_columns,
            "fingerprint_size": FINGERPRINT_SIZE,
            "radius": RADIUS
        },
        MODEL_FILE
    )

    with open(METRICS_FILE, "w") as file:
        json.dump(
            {
                "mean_roc_auc": mean_auc,
                "evaluated_descriptors": len(scores),
                "molecules": len(X),
                "descriptors": len(label_columns)
            },
            file,
            indent=4
        )

    print("\nSMELL MODEL TRAINING COMPLETE!")
    print("Saved:", MODEL_FILE)
    print("Saved:", METRICS_FILE)

    return model


def predict_smell(smiles, top_n=5):
    """Predict the top smell descriptors for a molecule."""

    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(
            "Train the model first using python smell_model.py"
        )

    saved = joblib.load(MODEL_FILE)

    model = saved["model"]
    labels = saved["labels"]

    fingerprint = molecule_fingerprint(smiles).reshape(1, -1)

    probabilities = model.predict_proba(fingerprint)

    results = []

    for index, label in enumerate(labels):
        classes = list(model.classes_[index])

        if 1 not in classes:
            continue

        positive_index = classes.index(1)

        confidence = probabilities[index][0][positive_index]

        results.append({
            "smell": label,
            "confidence": float(confidence)
        })

    results.sort(
        key=lambda item: item["confidence"],
        reverse=True
    )

    return results[:top_n]


if __name__ == "__main__":
    train_model()

    print("\nExample molecule prediction: Vanillin")

    example_smiles = "COc1cc(C=O)ccc1O"

    predictions = predict_smell(example_smiles)

    for item in predictions:
        print(
            f"{item['smell']}: "
            f"{item['confidence']:.2%}"
        )
