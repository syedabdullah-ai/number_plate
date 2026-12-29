import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from PIL import Image

from detector import open_image, detect_image, load_detector


class ImageTests(unittest.TestCase):
    def test_rgb_decode(self):
        buffer=BytesIO()
        Image.new("RGBA",(8,6),(1,2,3,255)).save(buffer,format="PNG")
        image=open_image(buffer.getvalue())
        self.assertEqual(image.mode,"RGB")
        self.assertEqual(image.size,(8,6))
        self.assertEqual(image.getpixel((0,0)),(1,2,3))

    def test_invalid_image_rejected(self):
        with self.assertRaises(ValueError):
            open_image(b"not an image")
        with self.assertRaises(ValueError):
            open_image(b"")
        buffer=BytesIO()
        Image.new("RGB",(2,2)).save(buffer,format="GIF")
        with self.assertRaisesRegex(ValueError,"Only JPEG and PNG"):
            open_image(buffer.getvalue())

    def test_no_external_model_fallback(self):
        with self.assertRaises(FileNotFoundError):
            load_detector(Path(__file__).with_name("missing-model.pt"))

    def test_bgr_to_rgb_and_empty_boxes(self):
        model=Mock()
        result=Mock()
        result.plot.return_value=np.array([[[255,0,0]]],dtype=np.uint8)
        result.boxes=[]
        model.predict.return_value=[result]
        image=Image.new("RGB",(1,1))
        annotated,count=detect_image(model,image)
        self.assertEqual(annotated.getpixel((0,0)),(0,0,255))
        self.assertEqual(count,0)
        model.predict.assert_called_once_with(source=image,device="cpu",verbose=False,save=False)

    def test_original_checkpoint_synthetic_image(self):
        model=load_detector(Path(__file__).with_name("best.pt"))
        # Synthetic plain image only: no personal or real vehicle identifiers.
        image=Image.new("RGB",(64,64),(225,225,225))
        annotated,count=detect_image(model,image)
        self.assertEqual(annotated.mode,"RGB")
        self.assertEqual(annotated.size,image.size)
        self.assertGreaterEqual(count,0)


if __name__=="__main__":
    unittest.main()
