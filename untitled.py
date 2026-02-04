# ===============================
# Imports
# ===============================
import os
import numpy as np
import pickle as pkl
import streamlit as st

from PIL import Image
from sklearn.neighbors import NearestNeighbors
from numpy.linalg import norm


# ===============================
# App Title
# ===============================
st.header("Fashion Recommendation System")


# ===============================
# Load Saved Data
# ===============================
image_features = pkl.load(open("Images_features.pkl", "rb"))
filenames = pkl.load(open("filenames.pkl", "rb"))


# ===============================
# Feature Extraction (SKLEARN STYLE)
# ===============================
def extract_features_from_images(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((224, 224))
    img_array = np.array(img).astype("float32")

    # Convert image: Image → 1D feature vector
    features = img_array.flatten()

    # Normalize features
    features = features / norm(features)

    return features


# ===============================
# Nearest Neighbors Model
# ===============================
neighbors = NearestNeighbors(
    n_neighbors=6,
    algorithm="brute",
    metric="euclidean"
)
neighbors.fit(image_features)


# ===============================
# File Upload
# ===============================
uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Create upload folder if not exists
    os.makedirs("upload", exist_ok=True)
    file_path = os.path.join("upload", uploaded_file.name)

    # Save uploaded image
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Show uploaded image
    st.subheader("Uploaded Image")
    st.image(uploaded_file)


    # ===============================
    # Extract Features & Predict
    # ===============================
    input_features = extract_features_from_images(file_path)
    distances, indices = neighbors.kneighbors([input_features])


    # ===============================
    # Display Recommendations
    # ===============================
    st.subheader("Recommended Images")

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.image(filenames[indices[0][1]])
    with col2:
        st.image(filenames[indices[0][2]])
    with col3:
        st.image(filenames[indices[0][3]])
    with col4:
        st.image(filenames[indices[0][4]])
    with col5:
        st.image(filenames[indices[0][5]])
