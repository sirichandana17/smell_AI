# 👃 AI Smell Detector

An intelligent electronic nose combining **molecular machine learning** and **simulated gas sensors** to analyze and predict smell characteristics from chemical molecules.

The system uses molecular structures to predict odor descriptors through deep learning and machine learning models, while a simulated electronic nose classifies selected smell samples using sensor-like readings.

## 🌟 Project Overview

The AI Smell Detector explores how artificial intelligence can identify and analyze smells using molecular information and electronic nose concepts.

Users can select a smell sample, analyze its associated chemical molecules, and view predictions from multiple models through an interactive Streamlit application.

### Key Features

- **Molecular Odor Prediction:** Predicts smell characteristics from molecular SMILES representations.
- **Deep Learning Model:** Uses an OpenPOM-based Message Passing Neural Network (MPNN).
- **Machine Learning Model:** Uses a Random Forest classifier with molecular fingerprints.
- **Electronic Nose Simulation:** Generates simulated gas sensor readings and classifies smell categories.
- **Model Comparison:** Compares odor descriptor predictions from the GNN and Random Forest models.
- **Individual Molecule Analysis:** Displays predictions for each molecule in a selected sample.
- **Interactive Dashboard:** Presents results through an easy-to-use Streamlit interface.

## 🧪 Supported Smell Samples

The application currently supports six predefined samples.

| Sample | Associated Molecules |
|---|---|
| ☕ Coffee | Furfural, Guaiacol, Vanillin, Furfuryl alcohol |
| 🍦 Vanilla | Vanillin, Ethyl vanillin, Vanillyl alcohol, Anisaldehyde |
| 🌿 Mint | Menthol, Menthone, Eucalyptol, Menthyl acetate |
| 🍋 Lemon | Limonene, Citral, Linalool, Geraniol |
| 🍌 Banana | Isoamyl acetate, Isoamyl alcohol, Butyl acetate, Ethyl butyrate |
| 🔥 Wood Smoke | Guaiacol, Phenol, Cresol, Syringol |

Each sample contains multiple chemical molecules represented using SMILES (Simplified Molecular Input Line Entry System).

## 🧠 Models and Methodology

The project combines three prediction components.

### 1. OpenPOM Molecular GNN

The molecular deep learning component uses the OpenPOM framework and a Message Passing Neural Network (MPNN).

**Workflow:**

1. Accepts the SMILES representation of a molecule.
2. Converts the molecular structure into a graph.
3. Extracts atom and bond features.
4. Applies message passing to learn molecular representations.
5. Predicts 138 odor-related descriptors.

**Model configuration:**
- Architecture: Message Passing Neural Network (MPNN)
- Framework: OpenPOM
- Message passing steps: 5
- Odor prediction tasks: 138
- Molecular dataset: 4,983 molecules
- Training: 5 epochs
- Model checkpoints: `checkpoint1.pt` to `checkpoint5.pt`

### 2. Molecular Random Forest Model

A Random Forest model provides an additional molecular odor prediction approach.

**Workflow:**

1. Receives a molecule's SMILES representation.
2. Generates a molecular fingerprint using RDKit.
3. Uses Morgan fingerprints to represent molecular structures.
4. Passes the fingerprint to the trained Random Forest model.
5. Predicts possible odor descriptors and their scores.

**Configuration:**
- Algorithm: Random Forest
- Fingerprint: Morgan Fingerprint
- Radius: 2
- Fingerprint size: 1,024 bits
- Output: Odor descriptor predictions

### 3. Simulated Electronic Nose

The electronic nose component simulates gas sensor readings and classifies smell samples.

It uses eight simulated sensor channels:

| Sensor Channel |
|---|
| Alcohol |
| Aldehyde |
| Ester |
| Humidity |
| Ketone |
| Phenol |
| Smoke |
| Terpene |

**Workflow:**

1. Generates simulated sensor readings for a selected sample.
2. Processes the readings using a trained Random Forest classifier.
3. Predicts the corresponding smell category.
4. Displays the predicted smell and classifier confidence.

The sensor classifier was trained using 1,200 simulated sensor records across six smell categories.

**Note:** The current implementation uses simulated readings rather than measurements from physical gas sensors.

## ⚙️ System Architecture

```text
                 USER
                   |
                   v
          Streamlit Web Interface
                   |
                   v
             Select Sample
                   |
                   v
          Extract Molecule SMILES
                   |
          +--------+--------+
          |                 |
          v                 v
    Molecular GNN      Molecular RF
     (OpenPOM)       (Morgan Fingerprints)
          |                 |
          v                 v
    138 Odor Scores   Odor Predictions
          |                 |
          +--------+--------+
                   |
                   v
          Compare Predictions
                   |
                   v
          Simulated Electronic Nose
                   |
                   v
          Sensor Classification
                   |
                   v
           Display Final Results
```

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Web Application | Streamlit |
| Deep Learning | PyTorch |
| Molecular Deep Learning | OpenPOM, DeepChem, DGL, DGL-LifeSci |
| Machine Learning | Scikit-learn |
| Cheminformatics | RDKit |
| Molecular Representation | SMILES, Morgan Fingerprints |
| Data Processing | NumPy, Pandas |
| Model Persistence | Joblib, PyTorch Checkpoints |
| Development Environment | Visual Studio Code, Google Colab |
| Version Control | Git, GitHub |

## 📁 Project Structure

```text
smell-ai/
│
├── app.py                  # Main Streamlit application
├── smell_model.py          # Molecular Random Forest model
├── sensor.py               # Simulated electronic nose
├── train_nose.py           # Sensor classifier training
├── test_app.py             # Application tests
│
├── samples.json             # Sample and molecule information
├── odor_tasks.json          # 138 odor prediction labels
├── model_config.json        # Model configuration
├── openpom_dataset.csv      # Molecular training dataset
│
├── checkpoint1.pt           # OpenPOM model checkpoints
├── checkpoint2.pt
├── checkpoint3.pt
├── checkpoint4.pt
├── checkpoint5.pt
│
├── smell_model.joblib       # Trained molecular RF model
├── nose_model.joblib        # Trained sensor classifier
├── smell_metrics.json       # Model evaluation metrics
│
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```

## 🚀 Installation and Setup

### Prerequisites

- Python 3.10
- Visual Studio Code
- Git
- Internet connection for initial dependency installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/sirichandana17/smell_AI.git
```

Navigate to the project directory:

```bash
cd smell_AI
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

**Important:** The OpenPOM, PyTorch, DGL, and DeepChem versions must be compatible. If installation fails, use the compatible Python 3.10 environment and package versions used during project development.

### Step 4: Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the URL displayed in the terminal. The default local address is:

```text
http://localhost:8501
```

## 📊 Application Workflow

The application provides the following analysis sections:

1. **Select a Smell Sample:** Choose one of the six available samples.
2. **Analyze the Smell:** Process the associated chemical molecules.
3. **Electronic Nose Results:** View the predicted smell category and simulated sensor readings.
4. **Molecular GNN Results:** View the odor descriptors predicted by the OpenPOM model.
5. **Molecular Random Forest Results:** View the descriptor predictions from the molecular RF model.
6. **GNN vs Random Forest Comparison:** Compare the predictions from both molecular models.
7. **Individual Molecule Analysis:** Inspect predictions for individual molecules.
8. **Sample Reference Descriptors:** View the predefined descriptors associated with the selected sample.
9. **Analysis Summary:** Review the combined analysis results.

## 📈 Experimental Results

The following results were observed during model development:

| Component | Experimental Result |
|---|---|
| OpenPOM GNN | Test ROC-AUC approximately 0.8032 |
| OpenPOM Validation | ROC-AUC approximately 0.8030 |
| Molecular Random Forest | Mean ROC-AUC approximately 0.8536 |
| Simulated Electronic Nose | 100% accuracy on the held-out simulated dataset |

**Important interpretation:**

- ROC-AUC measures the model's ability to distinguish positive and negative labels; it is not the same as classification accuracy.
- The electronic nose accuracy was measured on simulated data and does not represent real-world sensor performance.
- Molecular descriptor scores are model predictions, not experimentally measured odor concentrations.
- These results are experimental development metrics and may vary with training data, evaluation splits, and model configuration.

## 🔬 Example Output

For a selected sample such as Vanilla:

- Associated molecules are extracted and analyzed.
- The GNN predicts odor-related descriptors.
- The Random Forest model independently predicts odor descriptors.
- Both molecular models are compared.
- The simulated electronic nose predicts the sample category.
- Results are displayed in the Streamlit dashboard.

## 🔮 Future Enhancements

- Integrate physical gas sensors for real-time smell detection.
- Collect real-world sensor readings for model training.
- Expand the number of supported smell samples.
- Improve molecular prediction performance through additional training and evaluation.
- Explore molecular mixture prediction.
- Add real-time sensor monitoring and visualization.
- Deploy the application as a cloud-hosted web application.

## ⚠️ Limitations

- The electronic nose currently uses simulated sensor data.
- The application supports six predefined smell samples.
- Molecular predictions depend on the quality and coverage of the training dataset.
- Predicted odor descriptors are not a substitute for laboratory odor measurements.
- The arithmetic aggregation of molecular predictions is an approximation and does not model the full chemistry of mixtures.

## 👩‍💻 Author

**Siri Chandana Kanaparthi**

- GitHub: [@sirichandana17](https://github.com/sirichandana17)
- LinkedIn: [Siri Chandana](https://www.linkedin.com/in/siri-chandana-586958330/)
- Portfolio: [Personal Portfolio](https://sirichandana17.github.io/Portfolio/)

---

⭐ If you find this project interesting, consider giving the repository a star!

**AI Smell Detector — Exploring the intersection of molecular machine learning and artificial olfaction.**