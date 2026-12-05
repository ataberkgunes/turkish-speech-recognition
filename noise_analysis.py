
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import soundfile as sf

SAMPLE_RATE = 16000
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
N_MELS = 80

RESULTS_DIR = Path("results")
RECORDINGS_DIR = Path("recordings")

rng = np.random.default_rng(42)

# Load original audio
y, sr = librosa.load(
    RECORDINGS_DIR / "sample_01.wav",
    sr=SAMPLE_RATE
)

# Add Gaussian white noise
def add_noise(signal, snr_db):
    signal_power = np.mean(signal ** 2)

    noise = rng.normal(0, 1, len(signal))
    noise_power = np.mean(noise ** 2)

    target_noise_power = (
        signal_power / (10 ** (snr_db / 10))
    )

    noise = noise * np.sqrt(
        target_noise_power / noise_power
    )

    return signal + noise


# Generate noisy recordings
y_20db = add_noise(y, 20)
y_10db = add_noise(y, 10)

sf.write(
    RECORDINGS_DIR / "sample_01_20db.wav",
    y_20db,
    sr
)

sf.write(
    RECORDINGS_DIR / "sample_01_10db.wav",
    y_10db,
    sr
)


# Extract Log-Mel features
def get_log_mel(signal):
    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=sr,
        n_fft=N_FFT,
        win_length=WIN_LENGTH,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0
    )

    return librosa.power_to_db(
        mel,
        ref=1.0,
        top_db=None
    )


signals = [y, y_20db, y_10db]

titles = [
    "Original Audio",
    "Noisy Audio - SNR 20 dB",
    "Noisy Audio - SNR 10 dB"
]

spectrograms = [
    get_log_mel(signal)
    for signal in signals
]

vmax = max(m.max() for m in spectrograms)
vmin = vmax - 80

# Compare waveforms
fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 9),
    sharex=True,
    sharey=True
)

for ax, signal, title in zip(
    axes, signals, titles
):
    librosa.display.waveshow(
        signal,
        sr=sr,
        ax=ax
    )

    ax.set_title(title)
    ax.set_ylabel("Amplitude")

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "noise_waveform_comparison.png",
    dpi=300
)

plt.close(fig)

# Compare Log-Mel spectrograms
fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 12),
    sharex=True,
    constrained_layout=True
)

for ax, mel, title in zip(
    axes, spectrograms, titles
):
    img = librosa.display.specshow(
        mel,
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        cmap="magma",
        vmin=vmin,
        vmax=vmax,
        ax=ax
    )

    ax.set_title(title)

fig.colorbar(
    img,
    ax=axes,
    format="%+2.0f dB"
)

fig.savefig(
    RESULTS_DIR / "noise_log_mel_comparison.png",
    dpi=300
)

plt.close(fig)

print("Noise analysis completed.")
print("Original audio: OK")
print("20 dB SNR audio: OK")
print("10 dB SNR audio: OK")
print("Comparison plots saved.")
