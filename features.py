from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import librosa
import librosa.display
import matplotlib.pyplot as plt

SAMPLE_RATE = 16000
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
N_MELS = 80

AUDIO_PATH = Path("recordings/sample_01.wav")
RESULTS_DIR = Path("results")

RESULTS_DIR.mkdir(exist_ok=True)

# Load audio signal
y, sr = librosa.load(
    AUDIO_PATH,
    sr=SAMPLE_RATE,
    mono=True
)

# Calculate Mel spectrogram
mel = librosa.feature.melspectrogram(
    y=y,
    sr=sr,
    n_fft=N_FFT,
    win_length=WIN_LENGTH,
    hop_length=HOP_LENGTH,
    n_mels=N_MELS,
    power=2.0
)

# Convert to logarithmic scale
log_mel = librosa.power_to_db(
    mel,
    ref=1.0,
    top_db=80
)

# Plot waveform
plt.figure(figsize=(12, 4))

librosa.display.waveshow(y, sr=sr)

plt.title("Audio Waveform")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "waveform.png",
    dpi=300
)

plt.close()

# Plot Log-Mel spectrogram
plt.figure(figsize=(12, 5))

librosa.display.specshow(
    log_mel,
    sr=sr,
    hop_length=HOP_LENGTH,
    x_axis="time",
    y_axis="mel",
    cmap="magma"
)

plt.colorbar(format="%+2.0f dB")
plt.title("Log-Mel Spectrogram")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "log_mel.png",
    dpi=300
)

plt.close()

# Print signal information
print("Audio analysis completed.")
print(f"Sample rate: {sr} Hz")
print(f"Duration: {len(y) / sr:.2f} seconds")
print(f"Number of samples: {len(y)}")
print(f"FFT size: {N_FFT}")
print(f"Window length: {WIN_LENGTH}")
print(f"Hop length: {HOP_LENGTH}")
print(f"Mel bands: {N_MELS}")
print(f"Log-Mel shape: {log_mel.shape}")
print("Plots saved to results folder.")
