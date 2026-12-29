import hashlib
from pathlib import Path
import streamlit as st

from detector import open_image, load_detector, detect_image, MAX_BYTES

st.set_page_config(page_title="YOLO Object Detection | Image Demo", page_icon="🔎", layout="wide")

st.markdown("""
<style>
.demo-hero {border:1px solid #3d7e8f;border-radius:22px;padding:1.8rem;margin-bottom:1.2rem;
    background:linear-gradient(135deg,#0b3045,#176870);color:white;}
.demo-kicker {font-size:.78rem;letter-spacing:.13em;text-transform:uppercase;opacity:.9}
.demo-title {font-size:clamp(1.7rem,4vw,2.8rem);font-weight:800;margin:.2rem 0}
.demo-copy {max-width:66ch;font-size:1rem;opacity:.96}
[data-testid="stMetric"] {border:1px solid #46858d;border-radius:16px;padding:1rem}
</style>
<div class="demo-hero">
<div class="demo-kicker">Computer vision / educational image demo</div>
<div class="demo-title">YOLO Object Detection</div>
<div class="demo-copy">Run the original trained detector on one sample image, then compare the input and its annotated result side by side.</div>
</div>
""", unsafe_allow_html=True)

st.info("Use a synthetic or authorized, non-sensitive sample image. This demo draws detection boxes only; it does not read plate text, identify people, track vehicles, connect to cameras, or store a detection history.")
st.caption("The image is processed on the computer or app host running Streamlit, not in your browser. Run it locally for private image review.")

CHECKPOINT = Path(__file__).with_name("best.pt")


@st.cache_resource
def get_detector():
    return load_detector(CHECKPOINT)


def reset():
    st.session_state.upload_index += 1
    st.session_state.result = None


if "upload_index" not in st.session_state:
    st.session_state.upload_index = 0
if "result" not in st.session_state:
    st.session_state.result = None

uploaded = st.file_uploader("Upload one JPEG or PNG", type=["jpg","jpeg","png"],
                            key=f"image_{st.session_state.upload_index}",
                            help="Up to 12 MiB and 20 megapixels.")
if uploaded is None:
    st.session_state.result = None
    st.markdown("**How to use this demo**")
    st.write("1. Upload a synthetic or authorized sample image.\n\n2. Select Run detection.\n\n3. Compare the original image to the annotated output.")
else:
    if uploaded.size > MAX_BYTES:
        st.warning("Choose a JPEG or PNG under 12 MiB.")
        st.session_state.result = None
        st.stop()
    payload = uploaded.getvalue()
    fingerprint = hashlib.sha256(payload).hexdigest()
    previous = st.session_state.result
    if previous is not None and previous[0] != fingerprint:
        st.session_state.result = None
    try:
        image = open_image(payload)
    except ValueError as exc:
        st.error(str(exc))
        st.session_state.result = None
        st.stop()

    left,right = st.columns(2, gap="large")
    with left:
        st.subheader("Original")
        st.image(image, caption=f"{image.width} × {image.height} pixels", width="stretch")
        st.button("Clear image and result", on_click=reset, width="stretch")
    with right:
        st.subheader("Detection result")
        if st.button("Run detection", type="primary", width="stretch"):
            st.session_state.result = None
            try:
                with st.spinner("Running the bundled model on one image…"):
                    annotated,count = detect_image(get_detector(), image)
                st.session_state.result = (fingerprint,annotated,count)
            except Exception:
                st.error("Detection failed. Check the bundled best.pt file and installed dependencies, then try again.")
        result=st.session_state.result
        if result is not None and result[0]==fingerprint:
            _,annotated,count=result
            st.image(annotated,caption="Original model predictions",width="stretch")
            st.metric("Detected boxes",count)
            if count==0:
                st.warning("No objects were detected. That does not prove none are present.")
            st.caption("Detections are model estimates. False positives and missed objects are possible; no evaluation score is claimed.")
        else:
            st.info("Run detection to view the result here.")
st.divider()
st.caption("Educational computer-vision project • Python, Streamlit and Ultralytics YOLO • Original model retained")
