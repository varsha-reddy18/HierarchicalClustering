import pandas as pd
import joblib
import os

from sklearn.cluster import AgglomerativeClustering

df = pd.read_csv("data/moons_dataset.csv")

X = df[["Feature1", "Feature2"]]

model = AgglomerativeClustering(
    n_clusters=2,
    linkage='ward'
)

labels = model.fit_predict(X)

os.makedirs("models", exist_ok=True)

joblib.dump(model,
            "models/hierarchical_model.pkl")

print("Model Saved Successfully")