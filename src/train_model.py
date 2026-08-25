import os
import pandas as pd
import joblib

from sklearn.cluster import KMeans


os.makedirs("models", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

# Load original customer data
original = pd.read_csv("data/raw/customers.csv")

# Load PCA data
pca_df = pd.read_csv("data/processed/pca_data.csv")

X = pca_df[["PC1", "PC2"]]

# K-Means
kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X)

# Add cluster to original data
original["Cluster"] = clusters

# Save model
joblib.dump(
    kmeans,
    "models/kmeans_model.pkl"
)

# Save clustered customers
original.to_csv(
    "data/processed/clustered_customers.csv",
    index=False
)

# Business-friendly cluster profile
profile = original.groupby("Cluster").agg(
    Age=("Age", "mean"),
    Annual_Income=("Annual Income (k$)", "mean"),
    Spending_Score=("Spending Score (1-100)", "mean"),
    Customer_Count=("CustomerID", "count")
).round(2)

profile.to_csv(
    "data/processed/cluster_profile.csv"
)

print("K-Means training completed!")
print("\nCluster Profile:")
print(profile)