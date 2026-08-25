from fastapi import FastAPI
from pydantic import BaseModel
import sys
import os

sys.path.append(
    os.path.dirname(os.path.dirname(__file__))
)

from src.predict import predict_cluster


app = FastAPI(
    title="Customer Segmentation API",
    description="Customer segmentation using MinMaxScaler, PCA and K-Means",
    version="1.0.0"
)


class Customer(BaseModel):
    age: float
    income: float
    spending_score: float


@app.get("/")
def home():
    return {
        "message": "Customer Segmentation API is running",
        "status": "healthy"
    }


@app.post("/predict")
def predict(customer: Customer):

    cluster = predict_cluster(
        customer.age,
        customer.income,
        customer.spending_score
    )

    return {
        "cluster": cluster
    }