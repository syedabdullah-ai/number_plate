import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

class UiSmoke(unittest.TestCase):
    def test_initial_screen(self):
        app=AppTest.from_file(str(Path(__file__).with_name("app.py")),default_timeout=45).run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state["result"])

if __name__=="__main__":
    unittest.main()
