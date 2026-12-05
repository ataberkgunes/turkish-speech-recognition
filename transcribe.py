"""Run the exported Turkish speech recognizer on a local WAV file (CPU)."""
import argparse
import json
from pathlib import Path
import torch
from speech_model import CNNBiLSTMCTC, extract_features
from decoder import make_decoders


class SpeechRecognizer:
    def __init__(self, models_dir):
        models_dir = Path(models_dir)
        self.config = json.loads((models_dir / "config.json").read_text(encoding="utf-8"))
        vocab = json.loads((models_dir / "vocabulary.json").read_text(encoding="utf-8"))
        if (len(vocab) != self.config["num_classes"] or
                set(vocab.values()) != set(range(len(vocab))) or
                vocab["<blank>"] != self.config["blank_id"]):
            raise ValueError("Vocabulary and model configuration do not match")
        self.model = CNNBiLSTMCTC(len(vocab), self.config["n_mels"])
        self.model.load_state_dict(torch.load(models_dir / "speech_model.pth", map_location="cpu", weights_only=True))
        self.model.eval()
        _, self.decode = make_decoders(vocab, models_dir / "language_model.json")

    @torch.inference_mode()
    def transcribe(self, audio_bytes):
        features = extract_features(audio_bytes)
        x = torch.as_tensor(features, dtype=torch.float32).unsqueeze(0)
        log_probs, output_lengths = self.model(x, torch.tensor([x.size(1)], dtype=torch.long))
        return self.decode(log_probs[:int(output_lengths[0]), 0, :].numpy(),
                           beam_width=self.config["beam_width"], top_k=self.config["top_k"],
                           lm_weight=self.config["lm_weight"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Path to a WAV file")
    parser.add_argument("--models", type=Path, default=Path(__file__).parent / "models")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(SpeechRecognizer(args.models).transcribe(args.audio.read_bytes()))


if __name__ == "__main__":
    main()
