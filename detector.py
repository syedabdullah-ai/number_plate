"""Single-image inference helpers for the bundled educational YOLO detector."""
from io import BytesIO
from pathlib import Path
import warnings
import os

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 20_000_000
SUPPORTED_FORMATS = {"JPEG", "PNG"}


def open_image(payload):
    """Decode one bounded JPEG/PNG into an RGB image, respecting orientation."""
    if not payload or len(payload) > MAX_BYTES:
        raise ValueError("Choose a non-empty image under 12 MiB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(payload)) as image:
                if image.format not in SUPPORTED_FORMATS:
                    raise ValueError("Only JPEG and PNG images are supported.")
                if image.width * image.height > MAX_PIXELS:
                    raise ValueError("Image dimensions exceed the 20-megapixel limit.")
                return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("Could not decode a supported image. Try another JPEG or PNG.") from exc


def load_detector(checkpoint):
    """Use only the owner's existing bundled detector; no external model lookup."""
    path = Path(checkpoint).resolve()
    if not path.is_file():
        raise FileNotFoundError("The bundled best.pt checkpoint is missing.")
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO
    return YOLO(str(path), task="detect")


def detect_image(model, image):
    """Run the existing image-only detector and return an RGB visualization."""
    predictions = model.predict(source=image, device="cpu", verbose=False, save=False)
    if not predictions:
        raise ValueError("The detector returned no image result.")
    result = predictions[0]
    # Ultralytics returns the visualization as BGR. Convert exactly once.
    annotated = Image.fromarray(result.plot()[..., ::-1].copy())
    boxes = result.boxes
    count = 0 if boxes is None else len(boxes)
    return annotated, count
