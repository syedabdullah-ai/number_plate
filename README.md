# Plate Studio — License Plate Detection Lab

An educational computer-vision portfolio project using the repository's original
trained `best.pt` (class: **License-Plate**). A professionally designed
Streamlit interface accepts an approved sample image or a short uploaded video,
runs the bundled model on CPU and returns annotated media and a detection-event
table. Optional Tesseract OCR prints a separate text *candidate*, not a verified
registration.

## Run locally

Python 3.12 recommended; FFmpeg and Tesseract English language pack are needed
for video/OCR respectively (see `packages.txt`; use your operating system's
supported installer).

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

For Streamlit Community Cloud use `app.py`, Python 3.12, and the included
`requirements.txt`, `packages.txt`, and `.streamlit/config.toml`. The CPU wheels
avoid downloading CUDA libraries. Free hosting can sleep or hit CPU/memory
limits; local execution is recommended for private or larger media.

## Workflow

- Choose the built-in fictional image/video, or consent before uploading one
  non-sensitive sample you are authorized to process.
- Select the confidence threshold and optional offline OCR.
- Image: up to 12 MiB and 20 MP; display/inference preview downscales to 1280px.
- Video: MP4/MOV, up to 24 MiB, 12 seconds, 360 decoded frames, 1080p or rotated
  equivalent; sampling at around 2 FPS (at most 24 frames). Annotated H.264 MP4
  is a sampled preview, without audio; not full frame-rate tracking.
- Run the model explicitly. Download annotated media or the current-run CSV.
- Session records retain up to 300 newest detection events in memory, isolated
  to the current browser session, with an explicit clear button and CSV export.
  Rows include processed-at UTC, sampled frame number, media-relative time,
  detector class/score and optional OCR candidate/score. No deduplication,
  persistent shared records, camera feeds, external OCR API, vehicle/person
  identity lookup or location database.

Hosted inference receives media on the app host, not inside your device.
Short video files are written in a temporary directory cleaned immediately
after processing. No app-owned permanent upload storage or shared database.
The model's internal predictor holding prior frame references is released after
each inference run. Do not upload sensitive media to a public instance. Export
only your own authorized records; clearing app records does not erase a CSV
you already downloaded.

## Model evidence

The built-in image was AI-generated for this project: a fictional car with the deliberately fake DEMO 000 plate. The sample clip animates that image; it is not captured vehicle footage. The original trained checkpoint is unchanged. This repo contains **no labeled
held-out evaluation dataset or test metrics**; no accuracy/mAP claim is made.
A model confidence score is not accuracy. Synthetic sample output is a
functional smoke test only, not a generalization benchmark. OCR is optional and
may return inaccurate or blank candidates; scores are independent of YOLO
confidence. The original model may produce false positives and missed detections.

## Tests

```bash
python -m unittest discover -v
```

Tests use synthetic fixtures only and exercise original model loading and actual
inference, bounded input validation, BGR/RGB handling, video encoding and
sampling, session records, independent optional OCR and CSV escaping.
Never load an untrusted replacement checkpoint.
