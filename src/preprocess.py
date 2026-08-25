import os
import pandas as pd
import joblib

from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA


INPUT = "data/raw/customers.csv"
OUTPUT = "data/processed/processed_customers.csv"
PCA_OUTPUT = "data/processed/pca_data.csv"

os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

df = pd.read_csv(INPUT)

# Select features
X = df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]]

# Min-Max Scaling
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

joblib.dump(scaler, "models/scaler.pkl")

# PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

joblib.dump(pca, "models/pca_model.pkl")

processed = pd.DataFrame(
    X_scaled,
    columns=["Age_scaled", "Income_scaled", "Spending_scaled"]
)

processed.to_csv(OUTPUT, index=False)

pca_df = pd.DataFrame(
    X_pca,
    columns=["PC1", "PC2"]
)

pca_df.to_csv(PCA_OUTPUT, index=False)

print("Preprocessing completed!")
print("MinMaxScaler completed!")
print("PCA completed!")
print(f"Explained variance: {pca.explained_variance_ratio_}")