"""Model and feature extraction adapted directly from the original Colab notebook."""
import io
import librosa
import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

SAMPLE_RATE = 16000
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
N_MELS = 80

def extract_features(audio_bytes):

    audio, sr = sf.read(
        io.BytesIO(audio_bytes),
        dtype="float32",
        always_2d=True
    )

    # Convert to mono
    audio = audio.mean(axis=1)

    if len(audio) == 0:
        raise ValueError("Empty audio recording")

    # Resample if necessary
    if sr != SAMPLE_RATE:

        audio = librosa.resample(
            audio,
            orig_sr=sr,
            target_sr=SAMPLE_RATE
        )

    # Mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        win_length=WIN_LENGTH,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        window="hann",
        power=2.0
    )

    # Log-Mel transformation
    log_mel = librosa.power_to_db(
        mel,
        ref=1.0,
        top_db=80
    )

    # Feature normalization
    mean = log_mel.mean()
    std = log_mel.std()

    log_mel = (
        log_mel - mean
    ) / max(float(std), 1e-6)

    # Shape: Time frames x Mel bands
    features = log_mel.T.astype(np.float32)

    return features


class CNNBiLSTMCTC(nn.Module):

    def __init__(self, num_classes, n_mels=80):

        super().__init__()

        # Convolutional layers
        self.conv1 = nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=16,
                kernel_size=3,
                stride=(2, 2),
                padding=1
            ),
            nn.ReLU()
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                stride=(1, 2),
                padding=1
            ),
            nn.ReLU()
        )

        frequency_size = (n_mels + 3) // 4

        # Feature projection
        self.projection = nn.Sequential(
            nn.Linear(32 * frequency_size, 128),
            nn.LayerNorm(128),
            nn.ReLU()
        )

        # Bidirectional LSTM
        self.bilstm = nn.LSTM(
            input_size=128,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )

        # Character classification
        self.classifier = nn.Linear(
            256,
            num_classes
        )

    def forward(self, x, input_lengths):

        # Input: Batch x Time x Mel
        x = x.unsqueeze(1)

        # CNN layer 1
        x = self.conv1(x)

        output_lengths = (
            input_lengths.cpu() + 1
        ) // 2

        # Mask padded time frames
        time_indices = torch.arange(
            x.size(2),
            device=x.device
        )

        mask = (
            time_indices.unsqueeze(0)
            < output_lengths.to(x.device).unsqueeze(1)
        )

        x = x.masked_fill(
            ~mask[:, None, :, None],
            0.0
        )

        # CNN layer 2
        x = self.conv2(x)

        # Batch x Time x Channels x Frequency
        x = x.permute(0, 2, 1, 3)

        batch, time, channels, frequency = x.shape

        x = x.reshape(
            batch,
            time,
            channels * frequency
        )

        x = self.projection(x)

        # Ignore padded frames in LSTM
        packed = pack_padded_sequence(
            x,
            output_lengths,
            batch_first=True,
            enforce_sorted=False
        )

        packed, _ = self.bilstm(packed)

        x, _ = pad_packed_sequence(
            packed,
            batch_first=True
        )

        # Character probabilities
        x = self.classifier(x)

        x = torch.log_softmax(x, dim=-1)

        # CTC format: Time x Batch x Classes
        x = x.transpose(0, 1)

        return x, output_lengths
