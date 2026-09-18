import streamlit as st
import cv2
import numpy as np
import joblib
from PIL import Image
from skimage.feature import hog


# -----------------------------------
# Page Configuration
# -----------------------------------

st.set_page_config(
    page_title="Fabric Defect Detection",
    page_icon="🧵",
    layout="centered"
)


# -----------------------------------
# Load Model and Scaler
# -----------------------------------

model = joblib.load("fabric_knn_model.pkl")
scaler = joblib.load("fabric_scaler.pkl")


# -----------------------------------
# Image Size
# -----------------------------------

IMG_SIZE = (128, 128)


# -----------------------------------
# Feature Extraction
# -----------------------------------

def extract_features_from_image(img):

    # Resize image
    img = cv2.resize(img, IMG_SIZE)

    # Convert RGB image to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # HOG features
    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    # Color features
    mean_rgb = np.mean(img, axis=(0, 1))
    std_rgb = np.std(img, axis=(0, 1))

    color_features = np.concatenate(
        [mean_rgb, std_rgb]
    )

    # Combine HOG + Color features
    features = np.concatenate(
        [hog_features, color_features]
    )

    return features


# -----------------------------------
# Application Title
# -----------------------------------

st.title("🧵 Fabric Defect Detection")

st.write(
    "Upload a fabric image to detect whether it contains a defect."
)

st.info(
    "The model uses HOG texture features and RGB color features "
    "with a tuned KNN classifier."
)


# -----------------------------------
# Upload Image
# -----------------------------------

uploaded_file = st.file_uploader(
    "Upload Fabric Image",
    type=["jpg", "jpeg", "png"]
)


# -----------------------------------
# Prediction
# -----------------------------------

if uploaded_file is not None:

    # Open uploaded image
    image = Image.open(uploaded_file).convert("RGB")

    # Display image
    st.image(
        image,
        caption="Uploaded Fabric Image",
        use_container_width=True
    )

    st.write("### Prediction")

    if st.button("🔍 Predict"):

        # Convert PIL image to NumPy array
        img_array = np.array(image)

        # Extract features
        features = extract_features_from_image(img_array)

        # Convert to 2D array
        features = features.reshape(1, -1)

        # Scale features
        features_scaled = scaler.transform(features)

        # Make prediction
        prediction = model.predict(features_scaled)[0]

        # Display result
        if prediction == 1:

            st.error("⚠️ DEFECT DETECTED")

            st.write(
                "The model predicts that the uploaded fabric "
                "image contains a defect."
            )

        else:

            st.success("✅ NO DEFECT DETECTED")

            st.write(
                "The model predicts that the uploaded fabric "
                "image does not contain a defect."
            )