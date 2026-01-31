import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# =====================================================
# Page configuration (MUST be first Streamlit command)
# =====================================================
st.set_page_config(
    page_title="Malaria Diagnosis System",
    page_icon="🦠",
    layout="centered"
)

# =====================================================
# Custom CSS (Light medical theme)
# =====================================================
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #e3f2fd, #ffffff);
    }

    section.main > div {
        background-color: rgba(255, 255, 255, 0.85);
        padding: 30px;
        border-radius: 15px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }

    div[data-testid="stFileUploader"] {
        background-color: #f1f8ff;
        padding: 15px;
        border-radius: 10px;
    }

    h3 {
        color: #0d47a1;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# =====================================================
# Load trained model
# =====================================================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("malaria_model.h5")

model = load_model()

# =====================================================
# Title & Description
# =====================================================
st.markdown(
    "<h1 style='text-align: center;'>🦠 Malaria Diagnosis System</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align: center;'>Upload a blood smear image to detect malaria infection</p>",
    unsafe_allow_html=True
)

st.divider()

# =====================================================
# Image Upload
# =====================================================
uploaded_file = st.file_uploader(
    "📤 Upload Blood Smear Image",
    type=["jpg", "jpeg", "png"]
)

# =====================================================
# Prediction Logic
# =====================================================
if uploaded_file is not None:

    # Show image
    st.image(
        uploaded_file,
        caption="Uploaded Blood Smear Image",
        use_container_width=True
    )

    # Preprocess image
    img = image.load_img(uploaded_file, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    pred = model.predict(img_array)

    # Handle binary/sigmoid safely
    score = float(pred[0][0])
    confidence = abs(score - 0.5) * 2 * 100

    st.divider()

    # Result
    if score < 0.5:
        st.error("🦠 **Malaria Infected (Parasitized)**")
    else:
        st.success("✅ **Healthy (Uninfected)**")

    # Confidence
    st.markdown(f"### 🔍 Confidence: **{confidence:.2f}%**")
    st.progress(int(confidence))

    st.divider()

    # Disclaimer
    st.caption(
        "⚠️ *This system is for academic and research purposes only. "
        "It should not be used for real clinical diagnosis.*"
    )

