import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from scipy.cluster.hierarchy import dendrogram
from scipy.cluster.hierarchy import linkage

from sklearn.cluster import AgglomerativeClustering

# -------------------
# Config
# -------------------

st.set_page_config(
    page_title="Hierarchical Clustering",
    page_icon="🌙",
    layout="wide"
)

# -------------------
# CSS
# -------------------

with open("style.css") as f:
    st.markdown(
        f"<style>{f.read()}</style>",
        unsafe_allow_html=True
    )

# -------------------
# Load Data
# -------------------

df = pd.read_csv(
    "data/moons_dataset.csv"
)

# -------------------
# Header
# -------------------

st.markdown(
"""
<div class='main-header'>
🌙 Hierarchical Clustering on Make Moons Dataset
</div>
""",
unsafe_allow_html=True
)

# ==================
# SIDEBAR
# ==================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dataset Overview",
        "Visualizations",
        "Dendrogram",
        "Clustering Result"
    ]
)

# ==================
# OVERVIEW
# ==================

if page == "Dataset Overview":

    st.markdown(
    "<div class='section'>Dataset Overview</div>",
    unsafe_allow_html=True
    )

    st.write(df.head())

    st.write("Shape :", df.shape)

    st.write(df.describe())

# ==================
# VISUALIZATION
# ==================

elif page == "Visualizations":

    st.markdown(
    "<div class='section'>Dataset Visualization</div>",
    unsafe_allow_html=True
    )

    fig, ax = plt.subplots(figsize=(8,6))

    sns.scatterplot(
        data=df,
        x="Feature1",
        y="Feature2",
        color="purple"
    )

    ax.set_title("Make Moons Dataset")

    st.pyplot(fig)

# ==================
# DENDROGRAM
# ==================

elif page == "Dendrogram":

    st.markdown(
    "<div class='section'>Dendrogram</div>",
    unsafe_allow_html=True
    )

    method = st.sidebar.selectbox(
        "Linkage Method",
        [
            "ward",
            "single",
            "complete",
            "average"
        ]
    )

    linked = linkage(
        df,
        method=method
    )

    fig, ax = plt.subplots(
        figsize=(12,6)
    )

    dendrogram(linked)

    plt.title(
        f"Dendrogram ({method})"
    )

    st.pyplot(fig)

# ==================
# CLUSTER RESULT
# ==================

elif page == "Clustering Result":

    st.markdown(
    "<div class='section'>Cluster Visualization</div>",
    unsafe_allow_html=True
    )

    clusters = st.sidebar.slider(
        "Number of Clusters",
        2,
        10,
        2
    )

    model = AgglomerativeClustering(
        n_clusters=clusters,
        linkage='ward'
    )

    labels = model.fit_predict(df)

    df["Cluster"] = labels

    fig, ax = plt.subplots(
        figsize=(8,6)
    )

    sns.scatterplot(
        data=df,
        x="Feature1",
        y="Feature2",
        hue="Cluster",
        palette="Set1",
        s=80
    )

    plt.title(
        "Hierarchical Clustering Result"
    )

    st.pyplot(fig)

    st.success(
        f"{clusters} clusters created successfully."
    )