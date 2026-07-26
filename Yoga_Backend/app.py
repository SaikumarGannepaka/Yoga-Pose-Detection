import streamlit as st
import cv2
import numpy as np
from skimage.transform import resize
from skimage.io import imread
import joblib
import os
from PIL import Image
import matplotlib.pyplot as plt
import logging

# ==========================================
# SILENCE THE SCRIPT-RUN-CONTEXT WARNINGS
# ==========================================
st_logger = logging.getLogger("streamlit")
st_logger.setLevel(logging.ERROR)

# Set page config
st.set_page_config(page_title="Yoga Pose Classifier", layout="wide", initial_sidebar_state="expanded")

st.title("🧘 Yoga Pose Classifier")
st.write("Upload an image to classify yoga poses")

# Paths
model_folder = "model"
categories = ['Downdog', 'Goddess', 'Plank', 'Tree', 'Warrior1', 'Warrior2']  # Update with your actual categories

# Load model
@st.cache_resource
def load_model():
    model_file = os.path.join(model_folder, "ETC_Model.pkl")
    if os.path.exists(model_file):
        return joblib.load(model_file)
    else:
        st.error("Model file not found! Please train the model first.")
        return None

model = load_model()

# Sidebar
with st.sidebar:
    st.header("Settings")
    confidence = st.slider("Model loaded ✓", 0, 100, 100)

if model is None:
    st.error("⚠️ Model not available. Please run the training notebook first.")
else:
    # Create tabs
    tab1, tab2 = st.tabs(["Upload Image", "Test Sample"])
    
    with tab1:
        uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
        
        if uploaded_file is not None:
            # Read and display image
            image = Image.open(uploaded_file)
            col1, col2 = st.columns(2)
            
            with col1:
                # FIXED: Changed use_column_width to use_container_width
                st.image(image, caption="Uploaded Image", use_container_width=True)
            
            # Process image
            img_array = np.array(image)
            if len(img_array.shape) == 2:  # Grayscale
                img_array = np.stack([img_array] * 3, axis=-1)
            
            img_resized = resize(img_array, (64, 64, 3))
            img_preprocessed = img_resized.flatten().reshape(1, -1)
            
            # Make prediction
            prediction = model.predict(img_preprocessed)[0]
            predicted_class = categories[prediction]
            
            with col2:
                st.success(f"### Prediction: **{predicted_class}**")
                st.info(f"Class Index: {prediction}")
    
    with tab2:
        st.write("Test with a sample image from your dataset")
        test_image_path = r"C:\Users\saiku\OneDrive\Desktop\Project-k\TestImages\0-0.png"
        
        if os.path.exists(test_image_path):
            image = imread(test_image_path)
            img_resized = resize(image, (64, 64, 3))
            img_preprocessed = img_resized.flatten().reshape(1, -1)
            
            prediction = model.predict(img_preprocessed)[0]
            predicted_class = categories[prediction]
            
            col1, col2 = st.columns(2)
            with col1:
                # FIXED: Changed use_column_width to use_container_width
                st.image(image, caption="Test Image", use_container_width=True)
            with col2:
                st.success(f"### Prediction: **{predicted_class}**")
                st.info(f"Class Index: {prediction}")
        else:
            st.warning("Test image not found")

st.markdown("---")
st.caption("🔬 Yoga Pose Classification System")