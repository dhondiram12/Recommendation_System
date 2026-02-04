👗 Fashion Recommendation System using ML & Deep Learning

This project is a Fashion Recommendation System built using Machine Learning and Deep Learning techniques.
It recommends visually similar fashion items based on an uploaded image.

The goal of this project was to apply ML and Deep Learning concepts in a real-world, end-to-end project, not just theory.

🚀 Project Overview

Users can upload a fashion image (clothing item).

A CNN-based model (ResNet50) extracts image features.

A similarity algorithm finds visually similar fashion items.

Recommended images are displayed through a simple web interface.

This project helped me understand the complete ML project workflow, from data processing to model integration with a frontend.

🧠 How It Works (Workflow)

User uploads an image through the web interface

Image is preprocessed (resize, normalization)

A pretrained ResNet50 CNN extracts image features

Features are converted into numerical vectors

Nearest Neighbors algorithm finds similar images

Top similar fashion items are displayed as recommendations

🛠 Technologies & Libraries Used
Programming & ML

Python

NumPy

Pandas

Scikit-learn

Deep Learning

TensorFlow

Keras (ResNet50, GlobalMaxPooling)

Frontend / UI

Streamlit

Other Tools

Pickle (for saving/loading features)

OS module (file handling)

Git & GitHub

📌 Key Features

Image-based fashion recommendation

CNN-based feature extraction

Similarity search using Nearest Neighbors

Interactive and simple UI with Streamlit

End-to-end ML & Deep Learning implementation

📂 Project Structure
├── app.py                  # Streamlit UI code
├── Images_features.pkl     # Extracted image features
├── filenames.pkl           # Image file paths
├── upload/                 # Uploaded images
├── requirements.txt
└── README.md

▶️ How to Run the Project

Clone the repository

git clone 
cd Recommendation_System


Install dependencies

pip install -r requirements.txt


Run the Streamlit app

streamlit run app.py


Upload a fashion image and get recommendations 🎯

📈 What I Learned from This Project

How CNN models extract meaningful features from images

How to use pretrained models like ResNet50

How similarity-based recommendation systems work

How to integrate ML/DL models with a frontend

How real-world ML projects are structured and deployed
