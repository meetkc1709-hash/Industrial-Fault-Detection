
# Step 9.3.1: Import required libraries
import streamlit as st
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score
from pathlib import Path

# Step 9.3.2: Configure the website
st.set_page_config(
    page_title="Industrial Fault Detection",
    page_icon="⚙️",
    layout="wide"
)

# Step 9.3.3: Define project paths
BASE_DIR = Path(__file__).resolve().parent

# Step 9.3.4: Load the dataset and trained model
@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "data" / "ai4i2020.csv")

@st.cache_resource
def load_model():
    model = joblib.load(BASE_DIR / "models" / "random_forest_model.pkl")
    columns = joblib.load(BASE_DIR / "models" / "feature_columns.pkl")
    return model, columns

@st.cache_resource
def load_fault_models(data, columns):
    features = ["Air temperature [K]", "Process temperature [K]",
                "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]", "Type"]
    X = pd.get_dummies(data[features], columns=["Type"], dtype=int).reindex(columns=columns, fill_value=0)
    train, test = train_test_split(data.index, test_size=0.2, random_state=42,
                                  stratify=data["Machine failure"])
    models, metrics = {}, []
    for label in ["TWF", "HDF", "PWF", "OSF"]:
        y = data[label]
        clf = RandomForestClassifier(n_estimators=100, random_state=42,
                                     class_weight="balanced", n_jobs=1)
        clf.fit(X.loc[train], y.loc[train])
        pred = clf.predict(X.loc[test])
        models[label] = clf
        metrics.append({"Fault": label, "Test positives": int(y.loc[test].sum()),
                        "Precision": precision_score(y.loc[test], pred, zero_division=0),
                        "Recall": recall_score(y.loc[test], pred, zero_division=0),
                        "F1": f1_score(y.loc[test], pred, zero_division=0)})
    return models, metrics

df = load_data()
model, feature_columns = load_model()


import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

FEATURES = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]", "Type"]

def encode(data):
    return pd.get_dummies(data[FEATURES], columns=["Type"], dtype=int).reindex(columns=feature_columns, fill_value=0)

def score_band(score):
    return "Low" if score < .25 else "Moderate" if score < .5 else "High" if score < .75 else "Very high"

st.sidebar.title("Predictive maintenance")
page = st.sidebar.radio("Navigation", ["Overview", "Data analytics", "Fault prediction & explanations", "Batch analysis", "Model evaluation"])
st.sidebar.caption("AI4I 2020 synthetic dataset • educational prototype")

if page == 'Overview':
    # Step 9.3.5: Display website header
    st.title("⚙️ Industrial Equipment Fault Detection")

    st.write(
        "A Machine Learning-based platform for analyzing "
        "industrial equipment conditions and detecting potential failures."
    )

    st.divider()

    # Step 9.3.6: Display dataset summary
    st.subheader("Equipment Monitoring Dashboard")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Records", f"{len(df):,}")

    with col2:
        st.metric("Recorded Failures", int(df["Machine failure"].sum()))

    with col3:
        failure_rate = df["Machine failure"].mean() * 100
        st.metric("Failure Rate", f"{failure_rate:.2f}%")

    # Step 9.3.7: Display sample data
    st.subheader("Equipment Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    # Step 9.3.8: Display current project status
    st.info(
        "Baseline Random Forest model loaded successfully. "
        "Failure-type analysis is available after prediction."
    )



elif page == 'Data analytics':

    st.title("Interactive data analytics")
    types = st.multiselect("Product quality variants", ["L","M","H"], default=["L","M","H"])
    subset = df[df["Type"].isin(types)]
    if subset.empty:
        st.info("Select at least one product type.")
    else:
        st.metric("Selected records", len(subset))
        st.bar_chart(subset[["TWF","HDF","PWF","OSF","RNF"]].sum())
        st.caption("Recorded fault counts; multiple fault labels may overlap.")
        grouped = subset.groupby("Type")["Machine failure"].agg(["count","sum","mean"])
        grouped["Failure rate (%)"] = 100*grouped["mean"]
        st.bar_chart(grouped["Failure rate (%)"])
        field = st.selectbox("Operating parameter", FEATURES[:-1])
        st.plotly_chart(__import__("plotly.express",fromlist=["histogram"]).histogram(subset.assign(Status=subset["Machine failure"].map({0:"Normal",1:"Failure"})), x=field, color="Status", barmode="overlay", opacity=.65), use_container_width=True)
        st.dataframe(subset, use_container_width=True)

elif page == 'Fault prediction & explanations':
    # Step 10.1.1: Create the fault prediction section
    st.divider()
    st.subheader("Machine Fault Prediction")

    st.write(
        "Enter the operating conditions of an industrial machine "
        "to predict whether it is likely to experience a failure."
    )

    # Step 10.1.2: Create input fields
    col1, col2 = st.columns(2)

    with col1:
        air_temp = st.number_input(
            "Air Temperature (K)",
            min_value=250.0,
            max_value=350.0,
            value=300.0
        )

        process_temp = st.number_input(
            "Process Temperature (K)",
            min_value=250.0,
            max_value=400.0,
            value=310.0
        )

        rotational_speed = st.number_input(
            "Rotational Speed (RPM)",
            min_value=0,
            max_value=5000,
            value=1500
        )

    with col2:
        torque = st.number_input(
            "Torque (Nm)",
            min_value=0.0,
            max_value=100.0,
            value=40.0
        )

        tool_wear = st.number_input(
            "Tool Wear (min)",
            min_value=0,
            max_value=300,
            value=50
        )

        product_type = st.selectbox(
            "Product Type",
            options=["L", "M", "H"]
        )

    # Step 10.1.3: Create the prediction button
    if st.button("Predict Machine Failure"):
        st.session_state["last_inputs"] = (air_temp, process_temp, rotational_speed, torque, tool_wear, product_type)

    if st.session_state.get("last_inputs") == (air_temp, process_temp, rotational_speed, torque, tool_wear, product_type):

        # Step 10.1.4: Prepare input data
        input_data = pd.DataFrame([{
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": rotational_speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear,
            "Type": product_type
        }])

        # Step 10.1.5: Encode product type
        input_encoded = pd.get_dummies(
            input_data,
            columns=["Type"],
            dtype=int
        )

        # Step 10.1.6: Match training feature columns
        input_encoded = input_encoded.reindex(
            columns=feature_columns,
            fill_value=0
        )

        # Step 10.1.7: Make prediction
        prediction = model.predict(input_encoded)[0]

        failure_probability = model.predict_proba(
            input_encoded
        )[0][1]

        # Step 10.1.8: Display prediction results
        st.subheader("Prediction Results")

        if prediction == 1:
            st.error("Potential Machine Failure Detected!")
        else:
            st.success("Machine Operating Normally")

        st.metric(
            "Estimated Failure Score",
            f"{failure_probability * 100:.2f}%"
        )

        st.caption(
            "This is a model-generated estimate based on a "
            "synthetic dataset, not a validated real-world "
            "equipment failure probability."
        )

        st.metric("Model score band", score_band(failure_probability))
        st.caption("Illustrative score bands, not validated safety limits.")
        st.divider()
        st.subheader("Potential Failure Types")
        st.caption("Independent fault classifiers trained on synthetic data. Scores are not calibrated probabilities and do not sum to 100%. Multiple faults may be flagged, or none.")
        names = {"TWF": "Tool Wear Failure", "HDF": "Heat Dissipation Failure",
                 "PWF": "Power Failure", "OSF": "Overstrain Failure"}
        inspections = {"TWF": "Inspect tool condition and wear.",
                       "HDF": "Inspect cooling and temperature conditions.",
                       "PWF": "Inspect spindle power and operating load.",
                       "OSF": "Inspect mechanical loading and tool wear."}
        try:
            with st.spinner("Preparing cached failure-type models..."):
                fault_models, fault_metrics = load_fault_models(df, feature_columns)
            flagged = []
            scores = []
            for label, clf in fault_models.items():
                score = float(clf.predict_proba(input_encoded)[0][list(clf.classes_).index(1)])
                is_flagged = int(clf.predict(input_encoded)[0]) == 1
                scores.append((label, score, is_flagged))
            for label, score, is_flagged in sorted(scores, key=lambda x: x[1], reverse=True):
                st.write(f"**{names[label]} ({label})** — {score:.2%}" + (" — Flagged" if is_flagged else " — Not flagged"))
                st.progress(score)
                if is_flagged:
                    flagged.append(label)
                    st.caption(inspections[label])
            if not flagged:
                st.info("No specific modeled fault was flagged. This does not rule out failure.")
            if bool(flagged) != bool(prediction):
                st.warning("The independent fault classifiers and overall model disagree. Treat the results as uncertain.")
            with st.expander("Failure-type model evaluation (held-out test set)"):
                st.dataframe(pd.DataFrame(fault_metrics), use_container_width=True)
        except Exception as exc:
            st.warning("Failure-type analysis is unavailable. The original prediction remains available.")
            st.caption(str(exc))
        st.info("Random Failure (RNF): not reliably predictable from the supplied operating measurements; no score is assigned.")
        st.caption("Educational prototype only. Not a validated industrial diagnostic or safety system.")

        st.subheader("Local sensitivity analysis")
        st.caption("Change one input at a time to its dataset median (or most common product type). Differences are model sensitivity, not causal effects or SHAP values.")
        base = float(failure_probability)
        effects = []
        for field in FEATURES:
            reference = df[field].mode().iloc[0] if field == "Type" else df[field].median()
            alternate = input_data.copy()
            alternate[field] = reference
            score = float(model.predict_proba(encode(alternate))[0][1])
            effects.append({"Feature": field, "Current minus reference (percentage points)": 100*(base-score)})
        st.bar_chart(pd.DataFrame(effects).set_index("Feature"))
        st.subheader("What-if: tool wear")
        sweep = pd.concat([input_data]*31, ignore_index=True)
        sweep["Tool wear [min]"] = list(range(0,301,10))
        sweep["Failure score (%)"] = 100*model.predict_proba(encode(sweep))[:,1]
        st.line_chart(sweep.set_index("Tool wear [min]")["Failure score (%)"])
        st.caption("Other inputs held fixed. This is a model experiment, not a time-series forecast.")
        outside = [f for f in FEATURES[:-1] if not df[f].min() <= input_data[f].iloc[0] <= df[f].max()]
        if outside:
            st.warning("Outside observed training-data ranges: " + ", ".join(outside))

elif page == 'Batch analysis':

    st.title("Batch equipment analysis")
    st.write("Upload equipment measurements or analyze the included dataset. Predictions are vectorized, not distributed processing.")
    st.download_button("Download CSV template", df[FEATURES].head(5).to_csv(index=False), "equipment_template.csv", "text/csv")
    source = st.radio("Data source", ["Included dataset", "Upload CSV"])
    upload = st.file_uploader("Equipment CSV", type=["csv"]) if source == "Upload CSV" else None
    if st.button("Run batch analysis"):
        try:
            if source == "Upload CSV" and upload is None:
                raise ValueError("Upload a CSV first.")
            raw = pd.read_csv(upload, nrows=50001) if upload is not None else df.copy()
            if len(raw) > 50000 or raw.empty:
                raise ValueError("Provide 1 to 50,000 records.")
            missing = [f for f in FEATURES if f not in raw]
            if missing:
                raise ValueError("Missing columns: " + ", ".join(missing))
            clean = raw[FEATURES].copy()
            for f in FEATURES[:-1]:
                clean[f] = pd.to_numeric(clean[f], errors="raise")
            if not np.isfinite(clean[FEATURES[:-1]].to_numpy()).all() or not clean["Type"].isin(["L","M","H"]).all():
                raise ValueError("Inputs must be finite numeric values and product type L, M or H.")
            if (clean[FEATURES[:-1]] < 0).any().any():
                raise ValueError("Negative operating measurements are not accepted.")
            X = encode(clean)
            scores = model.predict_proba(X)[:,1]
            flags = model.predict(X)
            result = clean.copy()
            result["Failure score (%)"] = 100*scores
            result["Prediction"] = np.where(flags==1,"Flagged","Normal")
            result["Score band"] = [score_band(v) for v in scores]
            result["Outside observed range"] = False
            for f in FEATURES[:-1]:
                result["Outside observed range"] |= ~clean[f].between(df[f].min(),df[f].max())
            st.session_state["batch_result"] = result
        except Exception as exc:
            st.session_state.pop("batch_result",None)
            st.error(str(exc))
    if "batch_result" in st.session_state:
        result = st.session_state["batch_result"]
        c1,c2,c3 = st.columns(3)
        c1.metric("Analyzed",len(result))
        c2.metric("Normal",int((result["Prediction"]=="Normal").sum()))
        c3.metric("Flagged",int((result["Prediction"]=="Flagged").sum()))
        st.caption("Last completed batch. Included dataset contains training records; this is a throughput demonstration, not independent evaluation.")
        st.dataframe(result,use_container_width=True)
        st.download_button("Download predictions",result.to_csv(index=False),"equipment_predictions.csv","text/csv")

elif page == 'Model evaluation':

    st.title("Model evaluation")
    _, test = train_test_split(df.index,test_size=.2,random_state=42,stratify=df["Machine failure"])
    y = df.loc[test,"Machine failure"]
    p = model.predict(encode(df.loc[test]))
    cols = st.columns(4)
    for c,(name,value) in zip(cols,[("Accuracy",accuracy_score(y,p)),("Precision",precision_score(y,p,zero_division=0)),("Recall",recall_score(y,p,zero_division=0)),("F1",f1_score(y,p,zero_division=0))]):
        c.metric(name,f"{value:.2%}")
    st.write("Original training split reconstructed using seed 42; 20% held out.")
    st.dataframe(pd.DataFrame(confusion_matrix(y,p,labels=[0,1]),index=["Actual normal","Actual failure"],columns=["Predicted normal","Predicted failure"]))
    st.subheader("Global feature importance")
    st.bar_chart(pd.Series(model.feature_importances_,index=feature_columns).sort_values(ascending=False))
    st.caption("Impurity-based global importance, not a local explanation.")
    if st.button("Evaluate individual fault classifiers"):
        with st.spinner("Training and evaluating cached classifiers"):
            _, metrics = load_fault_models(df,feature_columns)
        st.dataframe(pd.DataFrame(metrics),use_container_width=True)

