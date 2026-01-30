import streamlit as st
from PIL import Image
import numpy as np
import cv2 as cv
import os
import tempfile
from pathlib import Path

# =====================
# 📦 Dynamic Path Setup
# =====================
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
PTS_FILE = BASE_DIR / "pts_in_hull.npy"
PROTOTXT_FILE = MODEL_DIR / "colorization_deploy_v2.prototxt"
CAFFE_MODEL_FILE = MODEL_DIR / "colorization_release_v2.caffemodel"

@st.cache_resource
def load_model():
    """Load colorization model and cluster centers dynamically from project directory."""
    # Check file existence
    for path in [PTS_FILE, PROTOTXT_FILE, CAFFE_MODEL_FILE]:
        if not path.exists():
            raise FileNotFoundError(f"❌ Missing required file: {path}")

    st.info("Loading model, please wait...")

    # Load cluster centers
    pts_in_hull = np.load(PTS_FILE)
    pts_in_hull = pts_in_hull.transpose().reshape(2, 313, 1, 1)

    # Load Caffe model
    net = cv.dnn.readNetFromCaffe(str(PROTOTXT_FILE), str(CAFFE_MODEL_FILE))
    net.getLayer(net.getLayerId('class8_ab')).blobs = [pts_in_hull.astype(np.float32)]
    net.getLayer(net.getLayerId('conv8_313_rh')).blobs = [np.full([1, 313], 2.606, np.float32)]

    st.success("✅ Model loaded successfully.")
    return net


def colorize_image(image, net):
    """Colorize input grayscale/SAR image using pretrained network."""
    image_cv = cv.cvtColor(np.array(image), cv.COLOR_RGB2BGR)
    image_cv = image_cv.astype(np.float32) / 255.0
    h, w = image_cv.shape[:2]

    lab = cv.cvtColor(image_cv, cv.COLOR_BGR2Lab)
    l_channel = lab[:, :, 0]

    l_rs = cv.resize(l_channel, (224, 224)) - 50
    net.setInput(cv.dnn.blobFromImage(l_rs))
    ab_dec = net.forward()[0, :, :, :].transpose((1, 2, 0))

    ab_dec_us = cv.resize(ab_dec, (w, h))
    lab_out = np.concatenate((l_channel[:, :, np.newaxis], ab_dec_us), axis=2)
    bgr_out = cv.cvtColor(lab_out, cv.COLOR_Lab2BGR)
    bgr_out = np.clip(bgr_out, 0, 1)

    return (bgr_out * 255).astype(np.uint8)


# =====================
# 🎨 Streamlit UI
# =====================
st.set_page_config(page_title="SAR IMAGE COLOURIZATION", layout="centered")
st.title("🛰️ SAR IMAGE COLOURIZATION")

# Load model
try:
    model = load_model()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

# Upload image
uploaded_file = st.file_uploader("📤 Upload a SAR image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Original Image", use_column_width=True)

    if st.button("🎨 Colorize"):
        with st.spinner("Colorizing..."):
            result = colorize_image(image, model)
            result_img = Image.fromarray(cv.cvtColor(result, cv.COLOR_BGR2RGB))
            st.image(result_img, caption="Colorized Image", use_column_width=True)

            # Download button
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_file:
                result_img.save(tmp_file.name)
                with open(tmp_file.name, "rb") as file:
                    st.download_button(
                        label="📥 Download Colorized Image",
                        data=file,
                        file_name="colorized_result.png",
                        mime="image/png",
                    )
