import streamlit as st
import sys
import os

sys.path.append(
    os.path.dirname(os.path.dirname(__file__))
)

from src.predict import predict_cluster


st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="👥",
    layout="centered"
)

st.title("👥 Customer Segmentation")
st.subheader("K-Means + MinMaxScaler + PCA")

st.write(
    "Enter customer information to predict the customer segment."
)

st.divider()

age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=30
)

income = st.number_input(
    "Annual Income (k$)",
    min_value=1,
    max_value=200,
    value=50
)

spending = st.slider(
    "Spending Score",
    min_value=1,
    max_value=100,
    value=50
)

if st.button(
    "Predict Customer Segment",
    use_container_width=True
):

    cluster = predict_cluster(
        age,
        income,
        spending
    )

    st.success(
        f"Predicted Customer Cluster: {cluster}"
    )

    st.info(
        "The prediction is generated using "
        "MinMaxScaler → PCA → K-Means."
    )