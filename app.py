import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ----------------------
# Page Config
# ----------------------
st.set_page_config(
    page_title="Skin Cancer Detection",
    page_icon="🩺",
    layout="centered",  # CENTERED layout
    initial_sidebar_state="collapsed"
)

# ----------------------
# Custom CSS for app look
# ----------------------
st.markdown("""
<style>
body {
    background-color: #D9F0FF;  /* light blue background */
}
.header-title {
    color: white;
    font-size: 45px;
    text-align: center;
    font-weight: bold;
    background-color: #3399FF; 
    padding: 20px;
    border-radius: 12px;
    margin-bottom: 30px;
}
.app-container {
    background-color: #ffffff;
    padding: 30px;
    border-radius: 15px;
    box-shadow: 3px 3px 15px rgba(0,0,0,0.1);
}
.upload-box {
    padding: 15px;
    border: 2px dashed #3399FF;
    border-radius: 10px;
    background-color: #E6F2FF;
    text-align: center;
    margin-bottom: 20px;
}
.result-box {
    padding: 15px;
    border-radius: 10px;
    background-color: #F0F8FF;
    border-left: 6px solid #3399FF;
    margin-bottom: 20px;
}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# ----------------------
# Header
# ----------------------
st.markdown("<div class='header-title'>🩺 Skin Cancer Detection</div>", unsafe_allow_html=True)

# ----------------------
# Main App Container
# ----------------------
st.markdown("<div class='app-container'>", unsafe_allow_html=True)

# ----------------------
# Load Model
# ----------------------
MODEL_PATH = "skin_cancer_model_final.keras"
model = tf.keras.models.load_model(MODEL_PATH)
CLASS_LABELS = ['AKIEC', 'BCC', 'BKL', 'DF', 'MEL', 'NV', 'VASC']

# ----------------------
# Upload Section
# ----------------------
st.markdown("### 📤 Upload Skin Image")
uploaded_file = st.file_uploader("Choose an image...", type=["jpg","jpeg","png"])

if uploaded_file:
    # Columns inside app container
    col1, col2 = st.columns([1, 1])

    # Left: Image
    with col1:
        st.markdown("<div class='upload-box'>", unsafe_allow_html=True)
        img = Image.open(uploaded_file)
        st.image(img, caption="Uploaded Image", width=250)
        st.markdown("</div>", unsafe_allow_html=True)

    # Right: Predictions
    with col2:
        # Preprocess
        img_resized = img.resize((224, 224))
        img_array = np.array(img_resized)/255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        pred = model.predict(img_array)
        class_index = np.argmax(pred)
        confidence = np.max(pred)

        st.markdown("<div class='result-box'>", unsafe_allow_html=True)
        st.subheader(f"🧬 Predicted Class: **{CLASS_LABELS[class_index]}**")
        st.write(f"**Confidence:** {confidence*100:.2f}%")
        st.markdown("</div>", unsafe_allow_html=True)

        # Probability chart
        st.markdown("### 📊 Probability Distribution")
        st.bar_chart(pred[0])

st.markdown("</div>", unsafe_allow_html=True)

# ----------------------
# Footer
# ----------------------
st.markdown("---")
st.markdown("<p style='text-align:center; color:#333333;'>This AI tool is for educational purposes only. Not a medical diagnosis.</p>", unsafe_allow_html=True)
