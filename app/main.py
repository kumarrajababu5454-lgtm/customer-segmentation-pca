import sys
import os

sys.path.append(
    os.path.dirname(os.path.dirname(__file__))
)

from fastapi import FastAPI
from pydantic import BaseModel

from src.predict import predict_cluster


app = FastAPI(
    title="Customer Segmentation API"
)


class Customer(BaseModel):

    age: float
    income: float
    spending_score: float


@app.get("/")
def home():

    return {
        "message": "Customer Segmentation API is running"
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