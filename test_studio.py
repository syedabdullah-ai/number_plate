from io import BytesIO
import csv
from pathlib import Path
import shutil
import unittest
from unittest.mock import Mock
import numpy as np
from PIL import Image, ImageDraw

from detector import load_detector
from studio import (
    ModelRunner, bounded_image, sample_image, synthetic_clip, analyze_image, analyze_video,
    read_plate, append_history, safe_csv, predict_frame, MAX_HISTORY, MAX_VIDEO_BYTES, _font,
)

class PipelineUnitTests(unittest.TestCase):
    def test_bounded_image_downscales(self):
        buf = BytesIO()
        Image.new("RGB", (1800, 900)).save(buf, format="PNG")
        self.assertEqual(bounded_image(buf.getvalue()).size, (1280, 640))

    def test_actual_box_extraction_and_annotation(self):
        box = Mock()
        box.xyxy = np.array([[8, 9, 60, 29]])
        box.conf = np.array([.8])
        box.cls = np.array([0])
        result = Mock()
        result.boxes = [box]
        result.names = {0: "License-Plate"}
        model = Mock()
        model.predict.return_value = [result]
        image = Image.new("RGB", (120, 80), "white")
        output = predict_frame(model, image, run_id=2, media="Video", frame=5, seconds=.4,
                               confidence=.25, ocr_budget=[0], timestamp="fixture")
        self.assertEqual(output.records[0]["detector_label"], "License-Plate")
        self.assertEqual(output.records[0]["detector_confidence"], .8)
        self.assertEqual(output.records[0]["time_seconds"], .4)
        self.assertEqual(output.records[0]["ocr_candidate"], "")
        self.assertNotEqual(output.preview.getpixel((8, 9)), image.getpixel((8, 9)))

    def test_history_bounded_and_csv_formula_neutralized(self):
        rows = [{"run": i, "detector_label": "=unsafe"} for i in range(MAX_HISTORY+12)]
        history = append_history([], rows)
        self.assertEqual(len(history), MAX_HISTORY)
        self.assertEqual(history[0]["run"], 12)
        data = list(csv.DictReader(safe_csv(history[:1]).decode().splitlines()))
        self.assertEqual(data[0]["detector_label"], "'=unsafe")

    def test_reject_bad_video(self):
        runner = ModelRunner(Mock())
        for payload, ext in [(b"", ".mp4"), (b"invalid", ".avi"), (b"invalid", ".mp4")]:
            with self.assertRaises(ValueError):
                analyze_video(runner, payload, ext, .25, False, 1)
        self.assertFalse(runner.model.predict.called)

    @unittest.skipUnless(shutil.which("tesseract"), "Tesseract unavailable")
    def test_ocr_candidate_is_independent(self):
        image = Image.new("RGB", (300, 76), "white")
        draw = ImageDraw.Draw(image)
        draw.text((150, 38), "DEMO 000", anchor="mm", font=_font(44), fill="black")
        text, score = read_plate(image)
        self.assertIn("DEMO", text)
        self.assertIn("000", text)
        self.assertTrue(0 <= score <= 1)

class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(2)
        cls.runner = ModelRunner(load_detector(Path(__file__).with_name("best.pt")))

    def test_image_real_checkpoint(self):
        self.assertEqual(self.runner.model.names[0], "License-Plate")
        original = sample_image()
        result = analyze_image(self.runner, original, .25, False, 1)
        self.assertEqual(result.preview.size, original.size)
        self.assertIsNone(self.runner.model.predictor)
        self.assertGreaterEqual(len(result.records), 1)
        for row in result.records:
            self.assertEqual(row["detector_label"], "License-Plate")
            self.assertGreaterEqual(row["detector_confidence"], .25)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg unavailable")
    def test_video_real_checkpoint_sampled_mp4(self):
        clip = synthetic_clip()
        output = analyze_video(self.runner, clip, ".mp4", .25, False, 2)
        self.assertEqual(output["samples"], 4)
        self.assertEqual(len(output["records"]), 4)
        self.assertEqual(output["sample_times"], [0,.5,1,1.5])
        self.assertIn(b"ftyp", output["video"][:24])
        self.assertLessEqual(len(output["video"]),MAX_VIDEO_BYTES)
        self.assertIsNone(self.runner.model.predictor)

if __name__ == "__main__":
    unittest.main()
