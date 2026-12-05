import io
import json
import unittest
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from decoder import make_decoders
from speech_model import extract_features
from transcribe import SpeechRecognizer

MODELS = Path(__file__).resolve().parents[1] / "models"


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.recognizer = SpeechRecognizer(MODELS)
        cls.vocab = json.loads((MODELS / "vocabulary.json").read_text(encoding="utf-8"))
        stream = io.BytesIO()
        samples = (0.2 * np.sin(2 * np.pi * 220 * np.arange(8000) / 16000)).astype(np.float32)
        sf.write(stream, samples, 16000, format="WAV")
        cls.audio = stream.getvalue()

    def test_features(self):
        features = extract_features(self.audio)
        self.assertEqual(features.shape[1], 80)
        self.assertTrue(np.isfinite(features).all())

    def test_ctc_repeat_and_blank(self):
        prefix, _ = make_decoders(self.vocab, MODELS / "language_model.json")
        a = self.vocab["a"]
        probs = np.full((3, len(self.vocab)), -100.0, dtype=np.float32)
        probs[0, a] = probs[1, self.vocab["<blank>"]] = probs[2, a] = 0.0
        self.assertEqual(prefix(probs), "aa")

    def test_exported_checkpoint_inference(self):
        # Synthetic tone is only a smoke test, not a speech accuracy test.
        self.assertIsInstance(self.recognizer.transcribe(self.audio), str)


if __name__ == "__main__":
    unittest.main()
