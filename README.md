# 👥 Customer Segmentation using PCA and K-Means

An end-to-end Machine Learning application that segments customers using **MinMaxScaler, PCA, and K-Means Clustering**.

The project includes the complete ML lifecycle:

**Data Collection → Preprocessing → Scaling → PCA → Clustering → Evaluation → Prediction → API → Web Application → Deployment**

---

## 🚀 Live Application

### 🌐 Streamlit Frontend

https://customer-segmentation-pca-yrjv3dj36mob8mamuktwwd.streamlit.app/

### ⚡ FastAPI Backend

https://customer-segmentation-pca.onrender.com/

### 📚 FastAPI Documentation

https://customer-segmentation-pca.onrender.com/docs

---

## 🎯 Project Objective

The objective of this project is to divide customers into meaningful groups based on their:

- Age
- Annual Income
- Spending Score

The application uses **unsupervised machine learning** because the customer segments are not predefined.

---

## 🏗️ Project Architecture

```text
                    Customer
                       │
                       ▼
              Streamlit Frontend
                       │
                       │ HTTP POST
                       ▼
              FastAPI Backend
                       │
                       ▼
               MinMaxScaler
                       │
                       ▼
                      PCA
                       │
                       ▼
                 K-Means Model
                       │
                       ▼
              Customer Cluster
                       │
                       ▼
              JSON API Response
                       │
                       ▼
              Streamlit Frontend




📊 Dataset

The project uses the Mall Customers Dataset.

The dataset contains:

Feature	Description
CustomerID	Unique customer identifier
Genre	Customer gender
Age	Customer age
Annual Income (k$)	Annual income
Spending Score (1-100)	Customer spending score

The dataset is downloaded automatically using Python.

🧹 Data Preprocessing

The numerical features used for the model are:

Age
Annual Income
Spending Score

The data is scaled using:

MinMaxScaler

This converts the features to a comparable range before applying PCA and K-Means.

🧠 PCA — Principal Component Analysis

PCA is used to reduce the three numerical features into two principal components:

PC1
PC2

The first two principal components explain approximately 75% of the variance in the dataset.

This also makes it possible to visualize the customer clusters in two dimensions.

🤖 K-Means Clustering

K-Means clustering is used to divide customers into:

5 customer segments

The final model uses:

n_clusters = 5
random_state = 42
n_init = 10
📈 Model Evaluation

Two techniques are used to evaluate the clustering:

1. Elbow Method

The Elbow Method is used to examine the relationship between:

Number of Clusters
        vs
Inertia

The resulting visualization is saved as:

data/processed/elbow.png
2. Silhouette Score

The following values were evaluated:

K	Silhouette Score
2	0.4736
3	0.4484
4	0.4379
5	0.4513
6	0.4504
7	0.4523
8	0.4144
9	0.4178
10	0.4331

The highest silhouette score in this experiment was:

K = 2
Score = 0.4736

However, K=5 was retained for the final application because it provides more detailed customer segmentation for business interpretation.

📊 Visualization

PCA is used to visualize the final customer clusters.

Generated visualization:

data/processed/customer_clusters.png

The Elbow Method visualization is generated as:

data/processed/elbow.png
📁 Project Structure
customer-segmentation-pca/
│
├── app/
│   ├── main.py
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   │   └── customers.csv
│   │
│   └── processed/
│       ├── clustered_customers.csv
│       ├── cluster_profile.csv
│       ├── customer_clusters.png
│       ├── elbow.png
│       ├── pca_data.csv
│       └── processed_customers.csv
│
├── models/
│   ├── kmeans_model.pkl
│   ├── pca_model.pkl
│   └── scaler.pkl
│
├── src/
│   ├── download_data.py
│   ├── preprocess.py
│   ├── train_model.py
│   ├── evaluate.py
│   ├── predict.py
│   └── visualize.py
│
├── tests/
│   └── test_model.py
│
├── .gitignore
├── README.md
└── requirements.txt
⚙️ Installation
1. Clone the Repository
git clone https://github.com/kumarrajababu5454-lgtm/customer-segmentation-pca.git
cd customer-segmentation-pca
2. Create Virtual Environment
python -m venv .venv
3. Activate Virtual Environment
Windows
.venv\Scripts\activate
4. Install Dependencies
pip install -r requirements.txt
▶️ Run the Machine Learning Pipeline
Step 1 — Download Dataset
python src/download_data.py
Step 2 — Preprocess Data
python src/preprocess.py

This performs:

Feature selection
MinMaxScaler
PCA
Step 3 — Train K-Means Model
python src/train_model.py

This creates the trained K-Means model and cluster profiles.

Step 4 — Evaluate Model
python src/evaluate.py

This generates:

Elbow Method
Silhouette Scores
Step 5 — Generate Visualization
python src/visualize.py
Step 6 — Test Prediction
python src/predict.py

Example output:

Predicted Cluster: 0
🌐 Run FastAPI Backend

Start the API:

uvicorn app.main:app --reload

Local API:

http://127.0.0.1:8000

Swagger documentation:

http://127.0.0.1:8000/docs
Prediction Endpoint
POST /predict

Example request:

{
  "age": 25,
  "income": 50,
  "spending_score": 80
}

Example response:

{
  "cluster": 0
}
🖥️ Run Streamlit Frontend

Start the application:

streamlit run app/streamlit_app.py

The frontend sends prediction requests to the deployed FastAPI backend.

Streamlit
    ↓
HTTP POST
    ↓
FastAPI
    ↓
ML Pipeline
    ↓
K-Means
    ↓
Cluster Prediction
☁️ Deployment

The application is deployed using:

Frontend

Streamlit Community Cloud

https://customer-segmentation-pca-yrjv3dj36mob8mamuktwwd.streamlit.app/
Backend

Render

https://customer-segmentation-pca.onrender.com/
API Documentation
https://customer-segmentation-pca.onrender.com/docs
🛠️ Technologies Used
Programming
Python
Data Science
Pandas
NumPy
Scikit-learn
Machine Learning
MinMaxScaler
PCA
K-Means Clustering
Silhouette Score
Visualization
Matplotlib
Seaborn
Backend
FastAPI
Uvicorn
Frontend
Streamlit
Version Control
Git
GitHub
Deployment
Streamlit Community Cloud
Render
📌 Key Features
Automatic dataset download
Data preprocessing pipeline
Feature scaling
Dimensionality reduction using PCA
K-Means customer segmentation
Elbow Method evaluation
Silhouette Score evaluation
PCA cluster visualization
Customer cluster prediction
REST API using FastAPI
Interactive Streamlit frontend
Deployed frontend
Deployed backend
GitHub version control
💡 Business Use Case

Customer segmentation can help businesses identify groups such as:

High Income + High Spending
        ↓
Potential Premium Customers

Low Income + High Spending
        ↓
Potential Target Customers

High Income + Low Spending
        ↓
Potential Opportunity Customers

These segments can be used for:

Personalized marketing
Customer targeting
Campaign optimization
Customer retention
Product recommendations
Marketing strategy
👨‍💻 Author

Rajababu Kumar

GitHub:

https://github.com/kumarrajababu5454-lgtm


### Ab save karo

```text
Ctrl + S

Then GitHub par push:

git add README.md
git commit -m "Improve README with project architecture and deployment"
git push
