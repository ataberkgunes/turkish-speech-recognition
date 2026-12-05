
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")

import librosa
import librosa.display
import matplotlib.pyplot as plt

SAMPLE_RATE = 16000

RESULTS_DIR = Path("results")
AUDIO_PATH = Path("recordings/sample_01.wav")

RESULTS_DIR.mkdir(exist_ok=True)

# Load original audio
y, sr = librosa.load(
    AUDIO_PATH,
    sr=SAMPLE_RATE,
    mono=True
)

# Extract Log-Mel spectrogram
def get_log_mel(n_fft, win_length, hop_length, n_mels):

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0
    )

    return librosa.power_to_db(
        mel,
        ref=1.0,
        top_db=None
    )


# Compare parameter configurations
def compare_parameters(configs, filename):

    spectrograms = []

    for title, n_fft, win, hop, n_mels in configs:

        mel = get_log_mel(
            n_fft,
            win,
            hop,
            n_mels
        )

        spectrograms.append(mel)

        experiment_results.append([
            filename,
            title,
            n_fft,
            win,
            hop,
            n_mels,
            mel.shape[0],
            mel.shape[1]
        ])

        print(f"{title}: {mel.shape}")

    vmax = max(m.max() for m in spectrograms)
    vmin = vmax - 80

    fig, axes = plt.subplots(
        len(configs), 1,
        figsize=(12, 4 * len(configs)),
        sharex=True,
        constrained_layout=True
    )

    for ax, mel, config in zip(
        axes, spectrograms, configs
    ):

        title, n_fft, win, hop, n_mels = config

        img = librosa.display.specshow(
            mel,
            sr=sr,
            hop_length=hop,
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
        RESULTS_DIR / filename,
        dpi=300
    )

    plt.close(fig)


experiment_results = []

# Experiment 1: FFT size
compare_parameters(
    [
        ("FFT Size = 512", 512, 400, 160, 80),
        ("FFT Size = 1024", 1024, 400, 160, 80)
    ],
    "fft_comparison.png"
)

# Experiment 2: Window length
compare_parameters(
    [
        ("Window Length = 256", 512, 256, 160, 80),
        ("Window Length = 400", 512, 400, 160, 80)
    ],
    "window_comparison.png"
)

# Experiment 3: Hop length
compare_parameters(
    [
        ("Hop Length = 80", 512, 400, 80, 80),
        ("Hop Length = 160", 512, 400, 160, 80),
        ("Hop Length = 320", 512, 400, 320, 80)
    ],
    "hop_comparison.png"
)

# Experiment 4: Mel bands
compare_parameters(
    [
        ("Mel Bands = 40", 512, 400, 160, 40),
        ("Mel Bands = 80", 512, 400, 160, 80),
        ("Mel Bands = 128", 512, 400, 160, 128)
    ],
    "mel_comparison.png"
)

# Save experiment results
with open(
    RESULTS_DIR / "parameter_results.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Experiment",
        "Configuration",
        "FFT Size",
        "Window Length",
        "Hop Length",
        "Mel Bands",
        "Frequency Bands",
        "Time Frames"
    ])

    writer.writerows(experiment_results)

print("\nParameter analysis completed.")
print("All plots and CSV results saved.")
