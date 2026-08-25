import joblib
import numpy as np


scaler = joblib.load("models/scaler.pkl")
pca = joblib.load("models/pca_model.pkl")
kmeans = joblib.load("models/kmeans_model.pkl")


def predict_cluster(age, income, spending_score):

    data = np.array([
        [age, income, spending_score]
    ])

    scaled = scaler.transform(data)

    reduced = pca.transform(scaled)

    cluster = kmeans.predict(reduced)[0]

    return int(cluster)


if __name__ == "__main__":

    cluster = predict_cluster(
        age=25,
        income=50,
        spending_score=80
    )

    print("Predicted Cluster:", cluster)