import os
import pandas as pd

url = "https://raw.githubusercontent.com/sharmaroshan/Clustering-of-Mall-Customers/master/Mall_Customers.csv"

os.makedirs("data/raw", exist_ok=True)

df = pd.read_csv(url)

df.to_csv("data/raw/customers.csv", index=False)

print("Dataset downloaded successfully!")
print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())