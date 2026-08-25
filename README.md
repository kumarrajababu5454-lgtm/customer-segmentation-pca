# Customer Segmentation using PCA and K-Means

An end-to-end Machine Learning application that segments customers using:

- MinMaxScaler
- Principal Component Analysis (PCA)
- K-Means Clustering
- Elbow Method
- Silhouette Score
- FastAPI
- Streamlit

## Project Workflow

```text
Customer Data
      ↓
Data Preprocessing
      ↓
MinMaxScaler
      ↓
PCA
      ↓
K-Means Clustering
      ↓
Model Evaluation
      ↓
Customer Segments
      ↓
FastAPI + Streamlit

Dataset

The project uses the Mall Customers dataset containing:

Customer ID
Gender
Age
Annual Income
Spending Score

The dataset is downloaded automatically using Python.

Machine Learning
Scaling

MinMaxScaler is used to scale the numerical features.

PCA

PCA reduces the three numerical features to two principal components.

The first two components explain approximately 75% of the variance.

K-Means

K-Means is used to divide customers into 5 segments.

Evaluation

The project evaluates different values of K using:

Elbow Method
Silhouette Score

The highest silhouette score in this experiment was obtained for K=2, while K=5 was retained to provide more detailed customer segmentation.

Project Structure
customer-segmentation-pca/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── src/
│   ├── download_data.py
│   ├── preprocess.py
│   ├── train_model.py
│   ├── predict.py
│   ├── evaluate.py
│   └── visualize.py
│
├── app/
│   ├── main.py
│   └── streamlit_app.py
│
├── tests/
│   └── test_model.py
│
├── requirements.txt
├── README.md
└── .gitignore
Installation

Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_URL
cd customer-segmentation-pca

Create virtual environment:

python -m venv .venv

Activate:

Windows:

.venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt
Run the Project

Download dataset:

python src/download_data.py

Preprocess data:

python src/preprocess.py

Train model:

python src/train_model.py

Evaluate:

python src/evaluate.py

Run prediction:

python src/predict.py
Streamlit

Run:

streamlit run app/streamlit_app.py
FastAPI

Run:

uvicorn app.main:app --reload

API documentation:

http://127.0.0.1:8000/docs
Technologies

Python
Pandas
NumPy
Scikit-learn
Matplotlib
Seaborn
FastAPI
Streamlit
Git
GitHub