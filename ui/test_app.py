"""Integration tests with existing CREMA-D samples and the saved Ridge model."""
from pathlib import Path
import sys
import unittest
from io import BytesIO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import CONFIG, InvalidClip, Predictor, inspect_clip
from src.predict import predict_recording
from src.splits import EMOTIONS
import numpy as np
import soundfile as sf


class VoiceTests(unittest.TestCase):
    def test_invalid_audio(self):
        for data in (b"not audio", b""):
            with self.assertRaises(InvalidClip):
                inspect_clip(data)
        for size in (400, 16000, 16000 * 31):
            buf = BytesIO()
            sf.write(buf, np.zeros(size), 16000, format="WAV")
            with self.assertRaises(InvalidClip):
                inspect_clip(buf.getvalue())

    def test_predictions_match_the_saved_model(self):
        predictor = Predictor()
        for name, expected in zip(CONFIG.demo_recordings, ("happy", "angry", "sad")):
            with self.subTest(clip=name):
                path = CONFIG.audio / name
                result = predictor.predict(path.read_bytes())
                self.assertEqual(result["emotion"], expected)
                self.assertEqual(set(result["scores"]), set(EMOTIONS))
                self.assertEqual(max(result["scores"], key=result["scores"].get), expected)
                self.assertEqual(predict_recording(path, predictor.bundle)[0], result["emotion"])


if __name__ == "__main__":
    unittest.main()
