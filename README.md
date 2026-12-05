# Turkish Speech Recognition

An experimental Turkish automatic speech recognition (ASR) system developed for the Signals and Systems course at Karadeniz Technical University. It combines digital signal analysis, Log-Mel feature extraction, a CNN-BiLSTM acoustic model trained with CTC loss, and character-level language-model decoding.

![Test WER and CER comparison](results/test_comparison.png)

## Architecture

```mermaid
flowchart LR
    A[WAV audio] --> B[16 kHz mono]
    B --> C[Normalized Log-Mel features]
    C --> D[Two convolutional layers]
    D --> E[128-dimensional projection]
    E --> F[Two-layer BiLSTM]
    F --> G[55-class CTC output]
    G --> H[Prefix beam search]
    I[Character 4-gram LM] --> H
    H --> J[Turkish text]
```

| Parameter | Value |
|---|---:|
| Sampling rate | 16,000 Hz |
| FFT size | 512 |
| Hann window length | 400 samples (25 ms) |
| Hop length | 160 samples (10 ms) |
| Mel bands | 80 |
| Beam width / top-k | 10 / 8 |
| Language model weight | 0.5 |

## Dataset and training

The original experiment uses the Turkish subset (`tr_tr`) of [Google FLEURS](https://huggingface.co/datasets/google/fleurs): 2,526 training, 338 validation and 743 independent test recordings. The baseline was trained for 20 epochs, followed by nine additional epochs with SpecAugment and a reduced learning rate. The character 4-gram language model was built only from training transcripts; decoder settings were selected on validation data.

## Recorded experimental results

| Method | Test WER (%) | Test CER (%) |
|---|---:|---:|
| Baseline + greedy | 95.47 | 41.07 |
| Improved + greedy | 92.66 | 37.19 |
| Improved + beam search | 92.53 | 36.55 |
| Improved + beam + 4-gram LM | **83.89** | **35.33** |

The final model reduced test WER by 11.58 percentage points and CER by 5.74 percentage points compared with the baseline. These are historical measurements from the submitted experiment, not new benchmark runs.

### Signal and noise analysis

![Log-Mel spectrogram](results/log_mel.png)

The original project compares FFT size, window length, hop length and Mel-band count. It also evaluates three speakers, three sentences and three noise conditions (27 tests).

| Condition | WER (%) | CER (%) | Samples |
|---|---:|---:|---:|
| Original | 108.33 | 59.40 | 9 |
| 20 dB SNR | 97.92 | 57.39 | 9 |
| 10 dB SNR | 100.00 | 66.67 | 9 |

![Multi-speaker noise comparison](results/multi_speaker_noise_comparison.png)

WER can exceed 100% due to insertion errors. The small improvement at 20 dB should not be generalized. The final model is an academic prototype, not a production-ready speech recognizer. The error rates remain high, and the contributions of SpecAugment and the learning-rate change were not isolated.

## Run the exported model locally

A CPU inference entry point was extracted from the original notebook; no retraining or dataset download is required. Python 3.11 is recommended for a fresh environment.

```bash
python -m pip install -r requirements-inference.txt
python transcribe.py path/to/your_audio.wav
```

The model accepts WAV audio, converts it to mono, and resamples it to 16 kHz if needed. The `models/` directory contains the original weights, configuration, vocabulary and language-model counts.

## Google Colab notebook

Open `Sinyaller_Projesi_Final.ipynb` in Colab. For a model demo, set `MODE = "demo"`, `DEMO_SOURCE = "zip"`, and leave the `RUN_...` flags false. Create a ZIP containing the four files inside `models/` at the ZIP root (not in a nested directory), upload it when prompted, and then upload a WAV file. The notebook retains its original Turkish experiment code and summary. Saved cell outputs were cleared for the portfolio copy; historical aggregate results are in `results/`.

Experiment mode uses the original Colab/Drive workflow. Existing training checkpoints are not included; reproducing training requires the FLEURS dataset, Colab and the notebook's retraining settings.

## Local signal analysis

```bash
python -m pip install -r requirements.txt
python record_audio.py
python features.py
python noise_analysis.py
python parameter_analysis.py
```

Enter `sample_01` when recording so that the analysis scripts find the expected WAV file. Alternatively, place your own `sample_01.wav` in `recordings/`. Microphone access and PortAudio may be needed. The original personal and multi-speaker recordings are excluded from this portfolio package.

## Tests

```bash
python -m unittest discover -s tests -v
```

The smoke tests check feature shape and finite values, repeated-character CTC decoding, and inference with the actual exported checkpoint. A synthetic audio tone is used; these tests do not establish speech recognition accuracy. GitHub Actions is configured to run the same tests.

## Repository structure

```text
models/                         Original exported model files
results/                        Aggregate CSVs and experiment plots
Sinyaller_Projesi_Final.ipynb     Training and experiment notebook
speech_model.py                 Model and feature extraction
decoder.py                      CTC and 4-gram decoding
transcribe.py                   Local CPU inference
features.py                     Waveform and Log-Mel plots
noise_analysis.py               SNR analysis
parameter_analysis.py           Feature parameter comparisons
record_audio.py                 Microphone recording
speaker_recording.py             Multi-speaker recording utility
tests/                          Inference smoke tests
```

## Attribution and distribution

Developed by Ataberk Güneş as a computer engineering course project (2026). FLEURS is distributed by Google under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); see its [dataset card](https://huggingface.co/datasets/google/fleurs) for attribution and citation details. The model and 4-gram counts were trained/derived from the Turkish subset. No raw FLEURS dataset or personal voice recordings are bundled. The MIT license below applies only to original code and documentation authored for this project. It does not relicense FLEURS or third-party material. The exported model weights and dataset-derived language-model artifacts are not covered by the MIT license; their distribution remains subject to applicable source-data terms and permissions.

## License

Original project code and documentation are licensed under the [MIT License](LICENSE). See Attribution and distribution above for the separate scope of model and dataset-derived artifacts.
