"""Bounded educational plate-detection workflows. No camera, tracking or shared storage."""
from __future__ import annotations

import csv
import io
import math
import re
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from detector import open_image

MAX_VIDEO_BYTES = 24 * 1024 * 1024
MAX_VIDEO_SECONDS = 12
MAX_VIDEO_FRAMES = 360
MAX_DIMENSION = 1920
MAX_VIDEO_PIXELS = 1920 * 1080
SAMPLE_FPS = 2
MAX_SAMPLES = 24
MAX_BOXES = 12
MAX_HISTORY = 300
MAX_OCR_CALLS = 10
FIELDS = ("run", "media", "frame", "time_seconds", "box", "detector_label",
          "detector_confidence", "ocr_candidate", "ocr_confidence", "run_utc")
DET_IMAGE_SIZE = 640


@dataclass
class Prediction:
    preview: Image.Image
    records: list[dict]


class ModelRunner:
    """Protect a shared CPU model; discard internal cached frame references after a run."""

    def __init__(self, model):
        self.model = model
        self.lock = threading.Lock()

    def release_frames(self):
        # Ultralytics holds its results, dataset and batch in the predictor. Dropping
        # the predictor prevents any prior uploaded frame persisting in the shared model.
        if hasattr(self.model, "predictor"):
            self.model.predictor = None


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def bounded_image(payload):
    """Use the original guarded decoder and shrink large images before inference."""
    original = open_image(payload)
    original.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    return original


def read_plate(crop):
    """Local OCR only; return a candidate (not an identity or validated plate)."""
    if not shutil.which("tesseract"):
        return "", None
    import cv2

    pixels = np.asarray(crop.convert("RGB"))
    if min(pixels.shape[:2]) < 8:
        return "", None
    grey = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    scale = min(4.0, max(1.0, 250.0 / max(1, grey.shape[0])))
    enlarged = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(enlarged, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if float(binary.mean()) < 115:
        binary = 255 - binary
    binary = cv2.copyMakeBorder(binary, 15, 15, 15, 15, cv2.BORDER_CONSTANT, value=255)
    ok, encoded = cv2.imencode(".png", binary)
    if not ok:
        return "", None
    try:
        result = subprocess.run(
            ["tesseract", "stdin", "stdout", "--psm", "7",
             "-l", "eng", "tsv"],
            input=encoded.tobytes(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=4, check=False,
        )
        if result.returncode:
            return "", None
        words, scores = [], []
        for row in csv.DictReader(io.StringIO(result.stdout.decode("utf-8", "replace")), delimiter="\t"):
            word = re.sub(r"[^A-Z0-9]", "", (row.get("text") or "").upper())[:20]
            try:
                score = float(row.get("conf", "-1"))
            except ValueError:
                continue
            if word and 0 <= score <= 100:
                words.append(word)
                scores.append(score)
        text = " ".join(words)[:24]
        return (text, round(sum(scores) / len(scores) / 100, 4)) if text and scores else ("", None)
    except (OSError, subprocess.TimeoutExpired):
        return "", None


def _font(size):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def predict_frame(model, image, *, run_id, media, frame, seconds, confidence, ocr_budget, timestamp):
    """Return actual detector boxes, confidence values and an original annotation."""
    predictions = model.predict(source=image, device="cpu", imgsz=DET_IMAGE_SIZE,
                                conf=confidence, max_det=MAX_BOXES, verbose=False, save=False)
    if not predictions:
        raise ValueError("The detector returned no frame result.")
    result = predictions[0]
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    width, height = preview.size
    font = _font(max(13, min(24, width // 43)))
    records = []
    if result.boxes is None:
        return Prediction(preview, records)
    for idx, box in enumerate(result.boxes[:MAX_BOXES], start=1):
        values = box.xyxy[0].tolist()
        if len(values) != 4 or not all(math.isfinite(v) for v in values):
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in values]
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        score = float(box.conf[0].item())
        if not math.isfinite(score) or not 0 <= score <= 1:
            continue
        category = int(box.cls[0].item())
        label = str(result.names.get(category, category) if isinstance(result.names, dict)
                    else result.names[category])[:48]
        candidate, ocr_score = "", None
        if ocr_budget[0] > 0:
            ocr_budget[0] -= 1
            candidate, ocr_score = read_plate(image.crop((x1, y1, x2, y2)))
        records.append({
            "run": run_id, "media": media, "frame": frame,
            "time_seconds": round(seconds, 3), "box": idx,
            "detector_label": label, "detector_confidence": round(score, 4),
            "ocr_candidate": candidate, "ocr_confidence": ocr_score, "run_utc": timestamp,
        })
        stroke = max(2, width // 260)
        draw.rectangle((x1, y1, x2, y2), outline="#31e9c3", width=stroke)
        text = f"{label} {score:.0%}"
        text_box = draw.textbbox((0, 0), text, font=font)
        tw, th = text_box[2] - text_box[0] + 12, text_box[3] - text_box[1] + 9
        top = max(0, y1 - th - 1)
        left = min(x1, max(0, width - tw))
        draw.rectangle((left, top, min(width, left + tw), min(height, top + th)),
                       fill="#0b2532")
        draw.text((left + 6, top + 3), text, font=font, fill="#31e9c3")
    return Prediction(preview, records)


def analyze_image(runner, image, confidence, ocr, run_id):
    with runner.lock:
        try:
            return predict_frame(runner.model, image, run_id=run_id, media="Image",
                                 frame=1, seconds=0, confidence=confidence,
                                 ocr_budget=[MAX_OCR_CALLS if ocr else 0], timestamp=utc_now())
        finally:
            runner.release_frames()


def sample_image(offset=0):
    """Generated fictional vehicle fixture, never a captured or registered plate."""
    asset = Path(__file__).with_name("assets") / "synthetic-demo.png"
    if asset.is_file():
        with Image.open(asset) as fixture:
            image = fixture.convert("RGB").resize((960, 540), Image.Resampling.LANCZOS)
        if offset:
            # Horizontal movement in the fictional clip; no new footage.
            moved = Image.new("RGB", image.size, "#718494")
            moved.paste(image, (offset, 0))
            return moved
        return image
    width, height = 960, 540
    image = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(image)
    for y in range(height):
        t = y / height
        if y < 270:
            color = (int(115 + 47 * t), int(167 + 35 * t), int(191 + 30 * t))
        else:
            color = (int(63 + 26 * t), int(71 + 21 * t), int(82 + 20 * t))
        draw.line((0, y, width, y), fill=color)
    draw.rectangle((0, 245, width, 270), fill="#546f6a")
    draw.rectangle((20, 278, 940, 286), fill="#acb6b2")
    draw.polygon([(340,540),(408,340),(430,340),(373,540)], fill="#c3b787")
    draw.polygon([(700,540),(612,340),(623,340),(735,540)], fill="#c3b787")
    # Soft silhouette and vehicle body, all original vector shapes.
    x = 170 + offset
    draw.ellipse((x-25, 397, x+645, 452), fill="#34414a")
    draw.polygon([(x+132,220),(x+209,121),(x+410,121),(x+500,220)], fill="#333f50", outline="#142433")
    draw.polygon([(x+152,211),(x+217,138),(x+401,138),(x+477,211)], fill="#344f69")
    draw.polygon([(x+217,138),(x+250,138),(x+355,211),(x+318,211)], fill="#5f8197")
    draw.rounded_rectangle((x+32,209,x+600,388), radius=48, fill="#52647a", outline="#263b4f", width=5)
    draw.rounded_rectangle((x+48,227,x+584,305), radius=24, fill="#6e8398")
    draw.rounded_rectangle((x+64,254,x+171,291), radius=9, fill="#e54f5d", outline="#562d3d",width=3)
    draw.rounded_rectangle((x+461,254,x+568,291), radius=9, fill="#e54f5d", outline="#562d3d",width=3)
    draw.line((x+76,273,x+158,273), fill="#f9b0ad",width=5)
    draw.line((x+475,273,x+556,273), fill="#f9b0ad",width=5)
    draw.rounded_rectangle((x+47,338,x+585,394),radius=20,fill="#35465a",outline="#22313f",width=3)
    draw.rounded_rectangle((x+61,360,x+141,424),radius=18,fill="#17232b")
    draw.rounded_rectangle((x+491,360,x+571,424),radius=18,fill="#17232b")
    draw.rectangle((x+192,305,x+440,373), fill="#202c36")
    draw.rounded_rectangle((x+202,311,x+430,361),radius=5,fill="#f8f5dd",outline="#b6b39c",width=3)
    draw.ellipse((x+208,333,x+214,339),fill="#7d8589")
    draw.ellipse((x+418,333,x+424,339),fill="#7d8589")
    plate = "DEMO 000"
    font = _font(34)
    draw.text((x+316,334),plate,anchor="mm",font=font,fill="#152029")
    draw.text((30,22),"SYNTHETIC SAMPLE  /  NOT A REAL VEHICLE",font=_font(17),fill="#122b39")
    return image


def synthetic_clip():
    """A tiny locally generated, fictional 2-second clip for the portfolio demo."""
    import cv2
    with tempfile.TemporaryDirectory(prefix="plate-fixture-") as temp:
        path = Path(temp) / "synthetic.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (960, 540))
        if not writer.isOpened():
            raise ValueError("The sample video encoder is unavailable.")
        try:
            for i in range(20):
                frame = np.asarray(sample_image(offset=-30 + i * 3))
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        return path.read_bytes()


def _encode_video(images, output, fps):
    """Use system ffmpeg, emit real H.264 MP4 for HTML5 playback."""
    executable = shutil.which("ffmpeg")
    if not executable:
        raise ValueError("Video preview requires ffmpeg. Install the included packages.txt dependencies.")
    width, height = images[0].size
    if width % 2 or height % 2:
        width -= width % 2
        height -= height % 2
    if min(width, height) < 2:
        raise ValueError("Video dimensions are too small.")
    # Frames are bounded; at most 24 * 720p RGB arrays exist at encode time.
    process = subprocess.Popen(
        [executable, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
         "-an", "-vcodec", "libx264", "-threads", "1", "-preset", "fast", "-crf", "24",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        for image in images:
            array = np.asarray(image.crop((0, 0, width, height)).convert("RGB"))
            process.stdin.write(array.tobytes())
        process.stdin.close()
        if process.wait(timeout=25):
            raise ValueError("Could not encode the annotated MP4.")
        if not output.is_file() or output.stat().st_size > MAX_VIDEO_BYTES:
            raise ValueError("Annotated MP4 exceeds the output size limit.")
        return output.read_bytes()
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("Could not encode the annotated video.") from exc
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def analyze_video(runner, payload, ext, confidence, ocr, run_id, progress=lambda *args: None):
    """Analyze 1-2 FPS of a short uploaded clip. No live stream or object tracking."""
    import cv2
    if not payload or len(payload) > MAX_VIDEO_BYTES:
        raise ValueError("Choose a non-empty MP4 or MOV under 24 MiB.")
    if ext.lower() not in {".mp4", ".mov"}:
        raise ValueError("Only MP4 and MOV are accepted.")
    # The temporary directory is removed on success, error, or interrupted run.
    with tempfile.TemporaryDirectory(prefix="plate-video-") as temp:
        source = Path(temp) / ("upload" + ext.lower())
        source.write_bytes(payload)
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            capture.release()
            raise ValueError("Could not decode that MP4 or MOV.")
        frames, rows, sample_times, count = [], [], [], 0
        budget = [MAX_OCR_CALLS if ocr else 0]
        timestamp = utc_now()
        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            w = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if not math.isfinite(fps) or fps < 1 or fps > 60:
                raise ValueError("Unknown or unsupported frame rate (1–60 FPS required).")
            if not math.isfinite(frame_count) or frame_count <= 0 or frame_count > MAX_VIDEO_FRAMES:
                raise ValueError("Use a clip with at most 360 frames (trim the clip first).")
            if frame_count / fps > MAX_VIDEO_SECONDS + 0.05:
                raise ValueError("Use a clip no longer than 12 seconds.")
            if min(w, h) < 16 or max(w, h) > MAX_DIMENSION or w*h > MAX_VIDEO_PIXELS:
                raise ValueError("Use a clip at or below 1920 × 1080 (or rotated equivalent).")
            output_fps = min(float(SAMPLE_FPS), fps)
            step = max(1, math.ceil(fps / output_fps))
            output_fps = fps / step
            with runner.lock:
                try:
                    while count < MAX_VIDEO_FRAMES:
                        if not capture.grab():
                            break
                        i = count
                        count += 1
                        if count / fps > MAX_VIDEO_SECONDS + 0.05:
                            raise ValueError("The decoded clip is longer than 12 seconds.")
                        if i % step or len(frames) >= MAX_SAMPLES:
                            continue
                        ok, decoded = capture.retrieve()
                        if not ok:
                            raise ValueError("A video frame could not be decoded.")
                        actual_h, actual_w = decoded.shape[:2]
                        if (min(actual_h, actual_w) < 16 or max(actual_h,actual_w) > MAX_DIMENSION
                                or actual_h * actual_w > MAX_VIDEO_PIXELS):
                            raise ValueError("Decoded frame exceeds the resolution limit.")
                        image = Image.fromarray(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB))
                        image.thumbnail((960, 720), Image.Resampling.LANCZOS)
                        if frames and image.size != frames[0].size:
                            raise ValueError("The clip changes resolution; use a fixed-resolution video.")
                        pred = predict_frame(
                            runner.model, image, run_id=run_id, media="Video",
                            frame=i+1, seconds=i/fps, confidence=confidence,
                            ocr_budget=budget, timestamp=timestamp,
                        )
                        frames.append(pred.preview)
                        sample_times.append(i/fps)
                        rows.extend(pred.records)
                        progress(min(1.0, count / frame_count), len(frames))
                    if count == MAX_VIDEO_FRAMES and capture.grab():
                        raise ValueError("The clip actually contains more than 360 frames.")
                finally:
                    runner.release_frames()
            if not frames:
                raise ValueError("No readable video frames.")
            encoded = _encode_video(frames, Path(temp) / "annotated.mp4", output_fps)
            return {"preview": frames[0], "video": encoded, "records": rows,
                    "samples": len(frames), "input_duration": count/fps,
                    "fps": output_fps, "sample_times": sample_times}
        finally:
            capture.release()


def append_history(prior, current):
    return (list(prior) + list(current))[-MAX_HISTORY:]


def safe_csv(rows):
    """CSV export; quote spreadsheet cells that could be interpreted as formulas."""
    def safe(value):
        if value is None:
            return ""
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
            return "'" + value
        return value
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=FIELDS, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: safe(row.get(k)) for k in FIELDS})
    return buffer.getvalue().encode("utf-8")
