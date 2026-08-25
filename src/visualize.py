import pandas as pd
import matplotlib.pyplot as plt

pca_df = pd.read_csv("data/processed/pca_data.csv")
cluster_df = pd.read_csv("data/processed/clustered_customers.csv")

pca_df["Cluster"] = cluster_df["Cluster"]

plt.figure(figsize=(9, 6))

plt.scatter(
    pca_df["PC1"],
    pca_df["PC2"],
    c=pca_df["Cluster"],
    cmap="viridis",
    s=60
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("Customer Segmentation using PCA + K-Means")

plt.colorbar(label="Cluster")

plt.tight_layout()

plt.savefig("data/processed/customer_clusters.png")

plt.show()

print("PCA cluster visualization saved successfully!")
