import shutil
import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

class UiSmoke(unittest.TestCase):
    def test_initial_screen(self):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=45).run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state["result"])

    def test_sample_image_and_session_reset(self):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")),default_timeout=60).run()
        next(b for b in app.button if b.label == "Run image detection").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["run_counter"], 1)
        self.assertEqual(app.session_state["result"]["samples"], 1)
        self.assertEqual(app.session_state["history"], app.session_state["result"]["records"])
        next(b for b in app.button if b.label == "Delete all records and media").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["history"], [])
        self.assertIsNone(app.session_state["result"])

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg unavailable")
    def test_sample_video_and_mode_change(self):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")),default_timeout=90).run()
        app.radio[0].set_value("Synthetic video").run()
        next(b for b in app.button if b.label == "Run video detection").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["result"]["samples"], 4)
        self.assertTrue(app.session_state["result"]["video"])
        app.radio[0].set_value("Upload image").run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state["result"])

if __name__ == "__main__":
    unittest.main()
