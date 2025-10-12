import streamlit as st
import joblib
import numpy as np
from sklearn.datasets import load_iris

# Load the trained RandomForest model
model = joblib.load("iris_random_forest_model.joblib")

# Map numeric predictions to species names
iris = load_iris()
target_names = iris.target_names  # ['setosa', 'versicolor', 'virginica']

# Streamlit UI
st.title("🌸 Iris Flower Prediction App")
st.write("Enter flower measurements to predict the species.")

# Input fields
sepal_length = st.number_input("Sepal length (cm)", min_value=0.0, step=0.1)
sepal_width = st.number_input("Sepal width (cm)", min_value=0.0, step=0.1)
petal_length = st.number_input("Petal length (cm)", min_value=0.0, step=0.1)
petal_width = st.number_input("Petal width (cm)", min_value=0.0, step=0.1)

# Prediction button
if st.button("Predict"):
    try:
        features = np.array([sepal_length, sepal_width, petal_length, petal_width]).reshape(1, -1)
        pred = model.predict(features)[0]
        flower_name = target_names[pred]

        st.success(f"🌼 The predicted species is: **{flower_name}**")
    except Exception as e:
        st.error(f"Error: {e}")
