
from pathlib import Path

import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 16000
DURATION = 5

RECORDINGS_DIR = Path("recordings")
RECORDINGS_DIR.mkdir(exist_ok=True)

filename = input("Kayit dosyasinin adi: ").strip()

if not filename:
    filename = "sample_01"

audio_path = RECORDINGS_DIR / f"{filename}.wav"

if audio_path.exists():
    raise FileExistsError(f"Dosya zaten mevcut: {audio_path}")

input("Kayda baslamak icin Enter tusuna basin...")

print("Ses kaydediliyor...")

audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="float32"
)

sd.wait()

sf.write(audio_path, audio, SAMPLE_RATE)

print("Ses kaydi tamamlandi.")
print(f"Dosya: {audio_path}")
print(f"Ornekleme frekansi: {SAMPLE_RATE} Hz")
print(f"Kayit suresi: {DURATION} saniye")
