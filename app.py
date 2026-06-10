import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Load scaler
with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

st.title("Wholesale Customer Segmentation using DBSCAN")

fresh = st.number_input("Fresh Products Spending", min_value=0)
milk = st.number_input("Milk Spending", min_value=0)
grocery = st.number_input("Grocery Spending", min_value=0)
frozen = st.number_input("Frozen Products Spending", min_value=0)
detergents = st.number_input("Detergents Paper Spending", min_value=0)
delicassen = st.number_input("Delicassen Spending", min_value=0)

if st.button("Predict Cluster"):

    # Load original data
    df = pd.read_csv("data/Wholesale customers data.csv")
    X = df.drop(columns=["Channel", "Region"])

    new_customer = pd.DataFrame(
        [[fresh, milk, grocery, frozen, detergents, delicassen]],
        columns=X.columns
    )

    X_new = pd.concat([X, new_customer], ignore_index=True)

    X_scaled = scaler.transform(X_new)

    from sklearn.cluster import DBSCAN

    model = DBSCAN(
        eps=1.5,
        min_samples=5
    )

    labels = model.fit_predict(X_scaled)

    cluster = labels[-1]

    if cluster == -1:
        st.error("Noise / Outlier Customer")
    else:
        st.success(f"Customer belongs to Cluster {cluster}")