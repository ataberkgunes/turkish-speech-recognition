
from pathlib import Path

import sounddevice as sd
import soundfile as sf
import numpy as np

SAMPLE_RATE = 16000
DURATION = 7

OUTPUT_DIR = Path("recordings/speakers")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SENTENCES = [
    "Bugün sinyaller ve sistemler dersine çalışıyorum.",
    "Bilgisayar mühendisliği okuyorum.",
    "Ses sinyalleri Fourier dönüşümü ile analiz edilebilir."
]

speaker_id = input("Konusmaci numarasi (01, 02, 03): ").strip()

if speaker_id not in ["01", "02", "03"]:
    raise ValueError("Gecersiz konusmaci numarasi.")

for index, sentence in enumerate(SENTENCES, start=1):

    filename = f"speaker_{speaker_id}_{index:02d}.wav"
    path = OUTPUT_DIR / filename

    if path.exists():
        print(f"Already recorded: {filename}")
        continue

    print("\n" + "=" * 50)
    print(f"Sentence {index}:")
    print(sentence)

    input("\nKayda baslamak icin Enter tusuna basin.")

    print("Recording...")

    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )

    sd.wait()

    sf.write(path, audio, SAMPLE_RATE)

    print("Recording completed.")
    print("Saved:", path)
    print(f"Peak amplitude: {np.max(np.abs(audio)):.4f}")

print("\nAll recordings completed.")
