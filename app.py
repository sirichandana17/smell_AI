
import json
import numpy as np
import pandas as pd
import streamlit as st
import joblib
import deepchem as dc

from rdkit import Chem
from openpom.models.mpnn_pom import MPNNPOMModel
from openpom.feat.graph_featurizer import GraphFeaturizer

from sensor import simulate_sensor_reading, SENSOR_NAMES


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Smell Detector",
    page_icon="👃",
    layout="wide"
)


# =====================================================
# GNN CONFIGURATION
# =====================================================

GNN_CONFIG = {
    "n_tasks": 138,
    "batch_size": 128,
    "node_out_feats": 100,
    "edge_hidden_feats": 75,
    "edge_out_feats": 100,
    "num_step_message_passing": 5,
    "mpnn_residual": True,
    "message_aggregator_type": "sum",
    "mode": "classification",
    "number_atom_features": 134,
    "number_bond_features": 6,
    "n_classes": 1,
    "readout_type": "set2set",
    "num_step_set2set": 3,
    "num_layer_set2set": 2,
    "ffn_hidden_list": [392, 392],
    "ffn_embeddings": 256,
    "ffn_activation": "relu",
    "ffn_dropout_p": 0.12,
    "ffn_dropout_at_input_no_act": False,
    "weight_decay": 1e-5,
    "optimizer_name": "adam",
    "device_name": "cpu"
}


# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_samples():

    with open("samples.json", "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_odor_tasks():

    with open("odor_tasks.json", "r", encoding="utf-8") as file:
        return json.load(file)


# =====================================================
# LOAD ELECTRONIC NOSE MODEL
# =====================================================

@st.cache_resource
def load_nose_model():

    saved = joblib.load("nose_model.joblib")

    return saved["model"]


# =====================================================
# LOAD OPENPOM GNN
# =====================================================

@st.cache_resource
def load_gnn_model():

    model = MPNNPOMModel(**GNN_CONFIG)

    model.restore(checkpoint="checkpoint5.pt")

    return model


@st.cache_resource
def load_graph_featurizer():

    return GraphFeaturizer()


# =====================================================
# OPENPOM GNN PREDICTION
# =====================================================

def predict_gnn(smiles, tasks, model, featurizer):

    molecule = Chem.MolFromSmiles(smiles)

    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    graphs = featurizer.featurize([smiles])

    dataset = dc.data.NumpyDataset(
        X=graphs,
        y=np.zeros((1, len(tasks)), dtype=np.float32),
        w=np.ones((1, len(tasks)), dtype=np.float32),
        ids=[smiles]
    )

    predictions = model.predict(dataset)

    probabilities = np.asarray(predictions)

    if probabilities.ndim == 3:

        probabilities = probabilities[0, :, 1]

    elif probabilities.ndim == 2:

        probabilities = probabilities[0]

    else:

        raise ValueError(
            f"Unexpected GNN output shape: {probabilities.shape}"
        )

    if len(probabilities) != len(tasks):

        raise ValueError(
            "GNN output does not match the odor descriptor count."
        )

    return {
        name: float(score)
        for name, score in zip(tasks, probabilities)
    }


# =====================================================
# MOLECULAR RANDOM FOREST PREDICTION
# =====================================================

def predict_rf(smiles):

    from smell_model import predict_smell

    results = predict_smell(smiles, top_n=138)

    return {
        item["smell"]: float(item["confidence"])
        for item in results
    }


# =====================================================
# AGGREGATE MOLECULAR PREDICTIONS
# =====================================================

def aggregate_predictions(predictions):

    if not predictions:
        return {}

    all_descriptors = set()

    for prediction in predictions:
        all_descriptors.update(prediction.keys())

    aggregated = {}

    for descriptor in all_descriptors:

        scores = [
            prediction[descriptor]
            for prediction in predictions
            if descriptor in prediction
        ]

        if scores:

            aggregated[descriptor] = float(np.mean(scores))

    return dict(
        sorted(
            aggregated.items(),
            key=lambda item: item[1],
            reverse=True
        )
    )


# =====================================================
# GNN VS RANDOM FOREST COMPARISON
# =====================================================

def compare_models(gnn_results, rf_results):

    common_descriptors = (
        set(gnn_results.keys()) &
        set(rf_results.keys())
    )

    comparison = []

    for descriptor in common_descriptors:

        gnn_score = gnn_results[descriptor]
        rf_score = rf_results[descriptor]

        difference = abs(gnn_score - rf_score)

        comparison.append({
            "Odor Descriptor": descriptor.title(),
            "OpenPOM GNN": round(gnn_score * 100, 2),
            "Random Forest": round(rf_score * 100, 2),
            "Difference": round(difference * 100, 2)
        })

    return pd.DataFrame(comparison).sort_values(
        by="Difference",
        ascending=True
    )


# =====================================================
# DISPLAY PREDICTIONS
# =====================================================

def display_predictions(results, top_n=10):

    sorted_results = sorted(
        results.items(),
        key=lambda item: item[1],
        reverse=True
    )

    for name, score in sorted_results[:top_n]:

        col1, col2 = st.columns([3, 1])

        with col1:
            st.write(f"**{name.title()}**")

        with col2:
            st.write(f"{score:.2%}")

        st.progress(
            max(0.0, min(1.0, score))
        )


# =====================================================
# HEADER
# =====================================================

st.title("👃 AI Smell Detector")

st.caption(
    "An intelligent electronic nose combining molecular "
    "machine learning and simulated gas sensors."
)

st.divider()


# =====================================================
# LOAD ALL MODELS
# =====================================================

try:

    samples = load_samples()
    odor_tasks = load_odor_tasks()

    nose_model = load_nose_model()
    gnn_model = load_gnn_model()
    featurizer = load_graph_featurizer()

except Exception as error:

    st.error(f"Could not load project models: {error}")
    st.stop()


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("Project Information")

st.sidebar.write("**Molecular AI:** OpenPOM MPNN GNN")
st.sidebar.write("**Molecular Baseline:** Random Forest")
st.sidebar.write("**Electronic Nose:** Random Forest")
st.sidebar.write("**Sensor Channels:** 8")
st.sidebar.write("**Odor Descriptors:** 138")
st.sidebar.write("**GNN Device:** CPU")

st.sidebar.divider()

st.sidebar.caption(
    "Molecular predictions are generated from "
    "SMILES representations of sample compounds."
)


# =====================================================
# SELECT SAMPLE
# =====================================================

st.subheader("1. Select a smell sample")

sample_key = st.selectbox(
    "Choose a sample",
    list(samples.keys()),
    format_func=lambda key: samples[key]["name"]
)

sample = samples[sample_key]

st.write(f"**Selected sample:** {sample['name']}")

st.write("### Associated molecules")

molecules = sample["molecules"]
molecule_names = list(molecules.keys())

st.write(f"Total molecules: **{len(molecule_names)}**")

molecule_table = pd.DataFrame({
    "Molecule": molecule_names,
    "SMILES": list(molecules.values())
})

st.dataframe(
    molecule_table,
    width="stretch",
    hide_index=True
)

st.divider()


# =====================================================
# ANALYZE SAMPLE
# =====================================================

st.subheader("2. Analyze the smell")

analyze_button = st.button(
    "👃 Sniff and Analyze All Molecules",
    type="primary",
    width="stretch"
)


if analyze_button:

    try:

        # ELECTRONIC NOSE

        with st.spinner("Simulating electronic nose sensors..."):

            readings = simulate_sensor_reading(sample_key)

            nose_prediction = nose_model.predict(
                readings.reshape(1, -1)
            )[0]

            nose_probabilities = nose_model.predict_proba(
                readings.reshape(1, -1)
            )[0]

            nose_confidence = float(
                np.max(nose_probabilities)
            )

        # MOLECULAR PREDICTIONS

        gnn_predictions = []
        rf_predictions = []
        individual_results = []

        progress = st.progress(0)
        status = st.empty()

        total = len(molecule_names)

        for index, (molecule_name, smiles) in enumerate(
            molecules.items()
        ):

            status.write(
                f"Analyzing molecule {index + 1}/{total}: "
                f"{molecule_name}"
            )

            # OpenPOM GNN

            gnn_result = predict_gnn(
                smiles,
                odor_tasks,
                gnn_model,
                featurizer
            )

            gnn_predictions.append(gnn_result)

            # Random Forest

            rf_result = predict_rf(smiles)

            rf_predictions.append(rf_result)

            individual_results.append({
                "molecule": molecule_name,
                "smiles": smiles,
                "gnn": gnn_result,
                "rf": rf_result
            })

            progress.progress(
                (index + 1) / total
            )

        status.success(
            f"Successfully analyzed all {total} molecules!"
        )

        # AGGREGATE RESULTS

        overall_gnn = aggregate_predictions(
            gnn_predictions
        )

        overall_rf = aggregate_predictions(
            rf_predictions
        )

        # SAVE RESULTS

        st.session_state["analysis"] = {
            "sample_key": sample_key,
            "readings": readings,
            "nose_prediction": nose_prediction,
            "nose_confidence": nose_confidence,
            "gnn_results": overall_gnn,
            "rf_results": overall_rf,
            "individual_results": individual_results
        }

        st.success(
            "Complete molecular and electronic nose analysis finished!"
        )

    except Exception as error:

        st.error(f"Analysis failed: {error}")
        st.exception(error)


# =====================================================
# DISPLAY RESULTS
# =====================================================

analysis = st.session_state.get("analysis")

if analysis and analysis["sample_key"] == sample_key:

    st.divider()

    # ELECTRONIC NOSE RESULTS

    st.subheader("3. Electronic Nose Results")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Predicted Smell",
            analysis["nose_prediction"].replace(
                "_", " "
            ).title()
        )

    with col2:

        st.metric(
            "Classifier Confidence",
            f"{analysis['nose_confidence']:.2%}"
        )

    st.write("### Simulated Sensor Readings")

    readings = analysis["readings"]

    sensor_data = pd.DataFrame({
        "Sensor": SENSOR_NAMES,
        "Reading": [
            round(float(value), 4)
            for value in readings
        ]
    })

    st.dataframe(
        sensor_data,
        width="stretch",
        hide_index=True
    )

    chart_data = pd.DataFrame({
        "Sensor": SENSOR_NAMES,
        "Response": readings
    }).set_index("Sensor")

    st.bar_chart(chart_data)

    # OVERALL GNN RESULTS

    st.divider()

    st.subheader("4. Overall Molecular GNN Results")

    st.caption(
        "Average odor descriptor predictions across "
        f"all {len(molecule_names)} molecules."
    )

    display_predictions(
        analysis["gnn_results"],
        top_n=10
    )

    # OVERALL RF RESULTS

    st.divider()

    st.subheader("5. Overall Molecular Random Forest Results")

    st.caption(
        "Average molecular Random Forest descriptor scores "
        f"across all {len(molecule_names)} molecules."
    )

    display_predictions(
        analysis["rf_results"],
        top_n=10
    )

    # MODEL COMPARISON

    st.divider()

    st.subheader("6. GNN vs Random Forest Comparison")

    st.caption(
        "Compare molecular odor descriptor scores predicted "
        "by both machine learning models."
    )

    comparison_df = compare_models(
        analysis["gnn_results"],
        analysis["rf_results"]
    )

    if not comparison_df.empty:

        st.write("### Closest Model Agreement")

        st.dataframe(
            comparison_df.head(10),
            width="stretch",
            hide_index=True
        )

        st.write("### Model Score Comparison")

        chart_df = comparison_df.head(10).set_index(
            "Odor Descriptor"
        )[["OpenPOM GNN", "Random Forest"]]

        st.bar_chart(chart_df)

        st.write("### Biggest Model Differences")

        biggest_differences = (
            comparison_df.nlargest(10, "Difference")
        )

        st.dataframe(
            biggest_differences,
            width="stretch",
            hide_index=True
        )

    else:

        st.warning(
            "No common odor descriptors were found."
        )

    # INDIVIDUAL MOLECULE RESULTS

    st.divider()

    st.subheader("7. Individual Molecule Analysis")

    st.caption(
        "Explore the molecular predictions for each compound."
    )

    for result in analysis["individual_results"]:

        with st.expander(result["molecule"]):

            st.write("**Molecular SMILES**")

            st.code(
                result["smiles"],
                language="text"
            )

            col1, col2 = st.columns(2)

            with col1:

                st.write("**OpenPOM GNN — Top 5**")

                display_predictions(
                    result["gnn"],
                    top_n=5
                )

            with col2:

                st.write("**Random Forest — Top 5**")

                display_predictions(
                    result["rf"],
                    top_n=5
                )

    # REFERENCE DESCRIPTORS

    st.divider()

    st.subheader("8. Sample Reference Descriptors")

    st.write(
        ", ".join(
            descriptor.title()
            for descriptor in sample["descriptors"]
        )
    )

    # ANALYSIS SUMMARY

    st.divider()

    st.subheader("9. Analysis Summary")

    summary_col1, summary_col2, summary_col3 = st.columns(3)

    with summary_col1:

        st.metric(
            "Molecules Analyzed",
            len(molecule_names)
        )

    with summary_col2:

        st.metric(
            "GNN Descriptors",
            len(analysis["gnn_results"])
        )

    with summary_col3:

        st.metric(
            "Sensor Channels",
            len(SENSOR_NAMES)
        )

else:

    st.info(
        "Select a smell sample and click "
        "'Sniff and Analyze All Molecules' to begin."
    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "AI Smell Detector | OpenPOM Molecular GNN | "
    "Molecular Random Forest | Simulated Electronic Nose"
)

st.caption(
    "Note: Sensor readings are simulated. Molecular "
    "descriptor scores are model outputs and are not "
    "experimentally measured odor concentrations."
)
