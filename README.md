# YOLO Object Detection — Image Demo

A local Streamlit companion to the original trained YOLO checkpoint (`best.pt`).
It accepts a single JPEG or PNG, runs the bundled model on the CPU, and displays
the annotated result alongside the original.

## Run

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Keep the trusted `best.pt` file next to `app.py`. It is the repository's original
model; the app does not fetch a replacement checkpoint or retrain it.

Choose a non-sensitive synthetic or authorized sample image (up to 12 MiB / 20
megapixels), select **Run detection**, and compare the results. Clear the image
to remove the current session's result. Input validation, RGB conversion and
no-detection states are handled explicitly.

## Scope and limitations

- The app is an educational single-image detector, not a tracking or surveillance
  system. There is no OCR, camera feed, identity lookup or saved detection history.
- It processes images on the computer/app host running Streamlit. Use a local
  instance for private images. The application does not send images to an AI API
  or save them as files.
- False positives and missed detections are possible; no test accuracy or mAP
  is claimed because the original evaluation dataset is not present in this
  repository.
- Never load an untrusted replacement model checkpoint.

## Tests

```bash
python -m unittest discover -v
```

Tests cover image decoding and bounds, BGR → RGB conversion, missing checkpoint
handling, original checkpoint execution on a synthetic blank image, and the
Streamlit initial screen.
