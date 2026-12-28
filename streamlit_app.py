import streamlit as st
import ultralytics
try:
    from ultralytics import YOLO
except ImportError as e:
    st.error(f"Failed to import YOLO: {e}. Ensure ultralytics and opencv-python-headless are installed.")
    st.stop()
import cv2
import numpy as np
from PIL import Image
import base64
from io import BytesIO
from huggingface_hub import hf_hub_download

# optional HEIC/AVIF support (only active if the packages are in requirements.txt)
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception as e:
    st.warning(f"HEIC support unavailable: {e}")

# custom title/icon
try:
    im = Image.open("App_Icon.jpg")  # cute squid
    st.set_page_config(page_title="TERRYv3", page_icon=im, layout="centered")
except FileNotFoundError:
    st.set_page_config(page_title="TERRYv3", layout="centered")

# header plus the instructions no one's gonna read anyways
st.title("🧫 TERRYv3")
st.markdown("""
Quantify bacterial colonies with automated YOLO-based object detection and manual human-in-the-loop corrections.""")
st.markdown("""It is **highly recommended** to read the [usage instructions and imaging recommendations](https://github.com/diyavakil/TERRYv1/blob/main/README.md) before use to ensure the best results. Still having issues, or want to submit suggestions for improvements? [Submit a support ticket](https://github.com/diyavakil/counterplushitl/issues/new) or [send me an email with your query](mailto:dvakil@ucmerced.edu).""")
st.markdown("""Looking for TERRYv1? It's still available [here](https://colonycounterv1.streamlit.app/)!""")

# these weights are too big for github, so uploaded to huggingface instead
@st.cache_resource
def load_weights():
    # Downloads the file to a local cache and returns the file path
    model_path = hf_hub_download(
        repo_id="diyavakil/TERRYv3",
        filename="weights.pt"
    )
    # Load your model using the returned model_path
    return model_path
