"""Plate Studio: the original owner's YOLO checkpoint, bounded educational media."""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import shutil
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/plate-studio-yolo")

import pandas as pd
import streamlit as st
from detector import load_detector, MAX_BYTES
from studio import (
    ModelRunner, analyze_image, analyze_video, append_history, bounded_image,
    safe_csv, sample_image, synthetic_clip, MAX_VIDEO_BYTES, MAX_HISTORY, FIELDS,
)

st.set_page_config(page_title="Plate Studio | Computer Vision Lab", page_icon="▣", layout="wide")

st.markdown("""
<style>
:root{--mint:#45e0bc;--line:#243c4f;--panel:#112738;}
.block-container{max-width:1280px;padding-top:2rem;padding-bottom:2rem;}
.plate-shell{border:1px solid #2c465a;border-radius:26px;padding:clamp(1.25rem,4vw,2.8rem);
    background:radial-gradient(ellipse at top right,#18565b 0%,transparent 50%),linear-gradient(135deg,#0b2235,#101f35);
    color:#f5fcff;margin:0 0 1.2rem;position:relative;overflow:hidden;box-shadow:0 14px 40px #07142450;}
.plate-shell::after{content:"";position:absolute;right:-22px;top:-30px;border:1px solid #45e0bc33;
    border-radius:34px;width:230px;height:155px;transform:rotate(-18deg);pointer-events:none;}
.plate-kicker{color:#45e0bc;font-size:.72rem;letter-spacing:.18em;font-weight:800;text-transform:uppercase;margin-bottom:.8rem}
.plate-name{font-size:clamp(2rem,5vw,3.4rem);letter-spacing:-.045em;font-weight:850;line-height:1.05;margin:.1rem 0 .8rem}
.plate-copy{max-width:62ch;color:#c5d9e7;font-size:1rem;line-height:1.65;margin:0}
.plate-badges{display:flex;flex-wrap:wrap;gap:.5rem;margin-top:1.2rem}
.plate-badges span{font-size:.7rem;font-weight:700;border:1px solid #366052;border-radius:100px;padding:.35rem .72rem;color:#bdf5e5;background:#1b3b3e;}
.plate-section{color:#45e0bc;letter-spacing:.13em;font-size:.74rem;font-weight:800;text-transform:uppercase;}
[data-testid="stMetric"]{background:linear-gradient(155deg,#132c3d,#10202f);border:1px solid #2c465a;border-radius:17px;padding:.85rem 1rem;min-height:107px;}
[data-testid="stMetricValue"]{font-size:clamp(1.45rem,3vw,2rem);letter-spacing:-.04em}
[data-testid="stMetricLabel"]{color:#b6d0dd}
[data-testid="stImage"] img{border:1px solid #2c465a;border-radius:15px;background:#101f2d;}
[data-testid="stFileUploaderDropzone"]{border:1px dashed #4c7b85;border-radius:15px;background:#112637;}
[data-testid="stTabs"] [role="tab"]{font-weight:700;}
[data-testid="stButton"] button[kind="primary"]{min-height:2.8rem;font-weight:800;}
[data-testid="stSidebar"]{border-right:1px solid #243c4f;}
@media(max-width:720px){.block-container{padding:4rem .8rem 1.6rem;}.plate-shell{border-radius:17px;padding:1.25rem;}.plate-shell::after{display:none;}
[data-testid="stMetric"]{min-height:90px;padding:.7rem}.plate-copy{font-size:.9rem;}}
</style>
<div class="plate-shell">
<div class="plate-kicker">Computer vision &nbsp;/&nbsp; portfolio project &nbsp;/&nbsp; experimental</div>
<div class="plate-name">Plate Studio<span style="color:#45e0bc">.</span></div>
<p class="plate-copy">Explore the original trained YOLO detector with one image or a short video. See bounding boxes, review optional text candidates and export your own session’s detection records.</p>
<div class="plate-badges"><span>ORIGINAL YOLO MODEL</span><span>IMAGE + VIDEO</span><span>LOCAL OCR ENGINE</span><span>SESSION-ONLY DATA</span></div>
</div>
""", unsafe_allow_html=True)

CHECKPOINT = Path(__file__).with_name("best.pt")

@st.cache_resource(show_spinner=False)
def get_detector():
    import torch
    torch.set_num_threads(2)
    return ModelRunner(load_detector(CHECKPOINT))


defaults = {"result": None, "history": [], "run_counter": 0, "upload_index": 0}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def reset_current():
    st.session_state.upload_index += 1
    st.session_state.result = None


def reset_all():
    reset_current()
    st.session_state.history = []
    st.session_state.run_counter = 0


def image_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def show_rows(rows):
    if not rows:
        st.info("No detection events to display.")
        return
    frame = pd.DataFrame(rows, columns=FIELDS)
    # Show readable labels while preserving exact machine-friendly CSV columns.
    frame = frame.rename(columns={"run": "Run", "media": "Media", "frame":"Frame",
                                  "time_seconds":"Time (s)", "box":"Box",
                                  "detector_label":"Class",
                                  "detector_confidence":"Detector confidence",
                                  "ocr_candidate":"OCR candidate",
                                  "ocr_confidence":"OCR confidence", "run_utc":"Processed at (UTC)"})
    st.dataframe(frame, hide_index=True, width="stretch",
                 column_config={
                   "Detector confidence": st.column_config.ProgressColumn("Detector confidence", min_value=0.0, max_value=1.0, format="%.2f"),
                   "OCR confidence": st.column_config.NumberColumn("OCR confidence", format="%.2f"),
                 })


with st.sidebar:
    st.markdown("### Run settings")
    st.caption("Change controls, then run detection. Results retain the settings used for that run.")
    threshold = st.slider("Minimum detector confidence", min_value=0.10, max_value=0.90,
                          value=0.25, step=0.05, format="%.2f")
    enable_ocr = st.toggle("Read text from detected crops", value=False,
                          help="Optional, offline OCR on up to 10 boxes per run. Text candidates can be incorrect. No OCR on skipped crops.")
    if enable_ocr and not shutil.which("tesseract"):
        st.warning("OCR engine unavailable on this host; detections remain available.")
        enable_ocr = False
    st.divider()
    st.markdown("**Privacy controls**")
    st.caption("No external inference API, camera access or database. Records are held in this browser session, not a shared records table. Uploaded media is processed on the app host; short video files are deleted after processing. For private media run locally.")
    st.button("Clear current media", on_click=reset_current, width="stretch")
    st.button("Clear all session records", on_click=reset_all, width="stretch")
    st.divider()
    st.caption("CPU limits: image ≤12 MiB / 20 MP; video ≤24 MiB, 12 sec, 360 frames and 1080p. Video samples around 2 FPS (max 24 frames).")

studio_tab, history_tab, notes_tab = st.tabs(["Detection studio", "Session records", "Model & limits"])

with studio_tab:
    st.markdown('<div class="plate-section">01 / Source</div>', unsafe_allow_html=True)
    source = st.radio("Choose source", ["Synthetic image", "Synthetic video", "Upload image", "Upload video"],
                      horizontal=True, label_visibility="collapsed")
    is_video = "video" in source.lower()
    is_upload = source.startswith("Upload")
    consent = True
    uploaded = None
    invalid = False
    image = None
    payload = None
    ext = ".mp4"
    if is_upload:
        consent = st.checkbox("I have permission to use this non-sensitive sample and understand it is processed on the app host.",
                              key="upload_consent")
        if consent:
            uploaded = st.file_uploader(
                "MP4 / MOV video" if is_video else "JPEG / PNG image",
                type=["mp4", "mov"] if is_video else ["jpg", "jpeg", "png"],
                key=f"media_{source}_{st.session_state.upload_index}",
                help=("Up to 24 MiB / 12 sec / 360 frames; max 1920×1080 or rotated equivalent."
                      if is_video else "Up to 12 MiB / 20 MP."),
            )
        if uploaded is not None:
            limit = MAX_VIDEO_BYTES if is_video else MAX_BYTES
            if uploaded.size > limit:
                st.error(f"Media exceeds the {limit // (1024*1024)} MiB limit.")
                invalid = True
            else:
                payload = uploaded.getvalue()
                ext = Path(uploaded.name).suffix.lower()
    else:
        st.caption("Built-in AI-generated fictional vehicle image and locally animated clip. No real registration or captured footage.")
    if (is_upload and (uploaded is None or not consent)) or invalid:
        st.session_state.result = None
        fingerprint = None
        st.info("Choose a built-in sample or upload one authorized, non-sensitive file.")
    elif is_video:
        fingerprint = hashlib.sha256(payload).hexdigest() if payload is not None else "synthetic-video-v1"
        st.caption("Short clip • output contains sampled annotated frames, not full-rate object tracking.")
    else:
        fingerprint = hashlib.sha256(payload).hexdigest() if payload is not None else "synthetic-image-v1"
        try:
            image = bounded_image(payload) if payload is not None else sample_image()
        except ValueError as exc:
            st.error(str(exc))
            invalid = True
            fingerprint = None
            st.session_state.result = None

    if st.session_state.result and st.session_state.result["fingerprint"] != (source, fingerprint):
        st.session_state.result = None

    st.markdown('<div class="plate-section">02 / Run inference</div>', unsafe_allow_html=True)
    run = st.button("Run video detection" if is_video else "Run image detection", type="primary",
                    width="stretch", disabled=invalid or fingerprint is None)
    if run:
        st.session_state.result = None
        next_id = st.session_state.run_counter + 1
        start = time.monotonic()
        try:
            progress_bar = st.progress(0, text="Preparing the original CPU detector…")
            runner = get_detector()
            if is_video:
                actual_payload = payload if payload is not None else synthetic_clip()
                result = analyze_video(runner, actual_payload, ext, threshold, enable_ocr, next_id,
                                       lambda p, n: progress_bar.progress(p, text=f"Analyzing sampled frame {n}…"))
            else:
                pred = analyze_image(runner, image, threshold, enable_ocr, next_id)
                result = {"preview": pred.preview, "records": pred.records, "samples": 1}
            progress_bar.progress(1.0, text="Detection complete.")
            progress_bar.empty()
            result.update(fingerprint=(source, fingerprint), threshold=threshold, ocr=enable_ocr,
                          elapsed=time.monotonic()-start, is_video=is_video, run=next_id)
            st.session_state.result = result
            st.session_state.history = append_history(st.session_state.history, result["records"])
            st.session_state.run_counter = next_id
        except ValueError as exc:
            if "progress_bar" in locals():
                progress_bar.empty()
            st.error(str(exc))
        except Exception:
            if "progress_bar" in locals():
                progress_bar.empty()
            st.error("Inference could not complete. Check the bundled model and system dependencies, or try a smaller clip. No records were saved.")

    result = st.session_state.result
    st.markdown('<div class="plate-section">03 / Visual review</div>', unsafe_allow_html=True)
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Source media")
        if image is not None:
            st.image(image, caption=f"Display size {image.width} × {image.height}", width="stretch")
        elif source == "Synthetic video":
            st.image(sample_image(), caption="AI-generated image used to animate the fictional video", width="stretch")
        elif uploaded is not None and is_video:
            st.info(f"Video ready • {uploaded.size/(1024*1024):.2f} MiB. Limits are validated on Run.")
        else:
            st.info("Source preview will appear here.")
    with right:
        st.subheader("Annotated output")
        if result:
            if result["is_video"]:
                st.video(result["video"], format="video/mp4")
                st.caption(f"{result['samples']} sampled frames • {result['fps']:.2f} preview FPS")
                st.download_button("Download annotated MP4", result["video"], "plate-annotated.mp4", "video/mp4", width="stretch")
            else:
                st.image(result["preview"], caption="Original model predictions", width="stretch")
                st.download_button("Download annotated PNG", image_bytes(result["preview"]), "plate-annotated.png", "image/png", width="stretch")
        else:
            st.info("Select Run detection to see actual model output. A first run may take a moment on free hosting.")

    if result:
        records = result["records"]
        confidence = sum(r["detector_confidence"] for r in records) / len(records) if records else None
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Detection events", len(records))
        m2.metric("Frames analyzed", result["samples"])
        m3.metric("Mean confidence", f"{confidence:.0%}" if confidence is not None else "—")
        m4.metric("Processing time", f"{result['elapsed']:.1f}s")
        st.caption(f"Run {result['run']} • threshold {result['threshold']:.2f} • OCR {'on' if result['ocr'] else 'off'}. Confidence is a model score, not test accuracy. Video events may repeat the same plate in different sampled frames; no identity or tracking is inferred.")
        if not records:
            st.warning("The detector found no plates at this threshold. That does not establish that no plate is present. A synthetic example can differ substantially from the training domain.")
        st.markdown("#### Current run records")
        show_rows(records)
        st.download_button("Export this run (CSV)", safe_csv(records), "plate-run.csv", "text/csv")

with history_tab:
    st.markdown("### Detection records")
    st.caption(f"Only this session • newest {MAX_HISTORY} event rows retained in memory • no cross-session database. Export CSV if you choose to retain your own authorized records.")
    m1, m2, m3 = st.columns(3)
    m1.metric("Completed runs", st.session_state.run_counter)
    m2.metric("Stored events", len(st.session_state.history))
    m3.metric("Scope", "Session")
    show_rows(st.session_state.history)
    st.download_button("Export session history (CSV)", safe_csv(st.session_state.history),
                       "plate-session-history.csv", "text/csv", width="stretch")
    st.button("Delete all records and media", on_click=reset_all, width="stretch")

with notes_tab:
    st.markdown("### Method and model evidence")
    st.markdown("""
**Pipeline:** authorized image or bounded clip → RGB conversion → original YOLO checkpoint → bounding boxes and detector scores → optional Tesseract OCR text candidates → annotated media and session-only rows.

**Evaluation:** the existing repository contains a trained `best.pt` but no labeled evaluation dataset or saved test scores. The app therefore makes no mAP, precision, recall or accuracy claim. An independently labeled held-out set is necessary to calculate them. A confidence score is not an accuracy percentage.

**Video:** short clips only; approximately two frames per second (maximum 24). This is sampled inference, not plate tracking across frames, not a live camera feed, and not a vehicle/person lookup. No location or registration database is queried. Output video contains sampled frames and no audio.

**OCR:** optional offline Tesseract, maximum ten crops per run. It can misread or return blank text, especially with low resolution, oblique angles, unfamiliar fonts or lighting. A candidate is not a verified registration.

**Privacy:** sample image and animated clip are fictional. Upload only non-sensitive media you are allowed to process. In hosted mode the media is received by Streamlit and processed on its server. Short video files are temporary, and the app neither provides a shared record store nor sends media to another AI service. Clear the session or export intentionally; run locally for private media.

**Stack:** Python · Ultralytics YOLO · Pillow · OpenCV · FFmpeg · Tesseract · Streamlit. The original model remains unchanged.
""")

st.divider()
st.caption("Plate Studio / educational computer-vision demonstration / bounded CPU processing / 2026")
