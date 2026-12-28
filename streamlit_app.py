import streamlit as st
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
    im = Image.open("App_Icon.jpg")  # lab logo
    st.set_page_config(page_title="TERRYv3", page_icon=im, layout="centered")
except FileNotFoundError:
    st.set_page_config(page_title="TERRYv3", layout="centered")

# header plus the instructions no one's gonna read anyways
st.title("🧫 TERRYv3")
st.markdown("""
Quantify bacterial colonies with automated YOLO-based object detection and manual human-in-the-loop corrections.""")
st.markdown("""It is **highly recommended** to read the [usage instructions and imaging recommendations](https://github.com/diyavakil/TERRYv1/blob/main/README.md) before use to ensure the best results. Still having issues, or want to submit suggestions for improvements? [Submit a support ticket](https://github.com/diyavakil/counterplushitl/issues/new) or [send me an email with your query](mailto:dvakil@ucmerced.edu).""")
st.markdown("""Looking for TERRYv1? It's still available [here](https://colonycounterv1.streamlit.app/)!""")

# TERRYv3 model weights are too big for github, so uploaded to huggingface instead
@st.cache_resource
def load_weights():
    # downloads the file to a local cache and returns the file path
    model_path = hf_hub_download(
        repo_id="diyavakil/TERRYv3",
        filename="weights.pt"
    )
    # load model using the returned model_path
    return model_path

def decode_image(uploaded):
    """Decode an uploaded file to a BGR OpenCV image. Tries OpenCV, then PIL."""
    data = uploaded.getvalue()
    info = f"name={uploaded.name}, type={uploaded.type}, size={len(data)} bytes, first bytes={data[:12]!r}"
    if len(data) == 0:
        raise ValueError(f"Uploaded file is empty. [{info}]")

    # try OpenCV first
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is not None:
        return img

    # fall back to PIL (handles HEIC/AVIF/MPO etc. when plugins are installed)
    try:
        pil = Image.open(BytesIO(data)).convert("RGB")
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except Exception as e:
        raise ValueError(f"Failed to decode image (OpenCV and PIL both failed: {e}). [{info}]")

# upload img
uploaded_file = st.file_uploader("Upload an image", type=["png", "heic", "jpeg", "jpg", "bmp", "webp", "tiff", "tif", "dng", "avif", "jp2", "mpo", "pfm"], help="Supported formats: PNG, HEIC, JPEG/JPG, BMP, WEBP, TIFF/TIF, DNG, AVIF, JP2, MPO, PFM")
if uploaded_file is not None:
    try:
        with st.spinner("Loading image..."):
            img = decode_image(uploaded_file)

        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Original Image", use_container_width=True)

        # options for YOLO
        with st.expander("YOLO Detection Options", expanded=True): # expander? i hardly know her
            conf_threshold = st.slider("Confidence threshold", min_value=0.0, max_value=1.0, value=0.0, step=0.01, help="Filter out detections below this confidence level. It is not recommended to adjust this value unless you have a large number of false positive detections. Otherwise, keep it at 0.00.")
            show_conf = st.checkbox("Show confidence values", value=False, help="Display confidence scores for each detected colony. It is recommended to keep this setting off to make it easier to perform the manual corrections.")

    except Exception as e:
        st.error(f"Error processing image: {e}")
