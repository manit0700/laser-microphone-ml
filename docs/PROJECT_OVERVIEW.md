# Laser Microphone — End-to-End Project Overview

Team Eclipse · UT Arlington CSE Senior Design (CSE 4316/4317) · July – December 2026

This page explains the whole project in one place: what was built, how a spoken
digit travels from the air to a number on the screen, how the model was trained,
what was measured, and what is still open. Every number names the file it comes
from and the machine it was measured on. Detailed records live in
[EXPERIMENTS.md](EXPERIMENTS.md) and the `results/` folders.

---

## 1. The idea

Sound makes a surface vibrate. A laser beam reflected off that surface moves by
a tiny amount with each vibration. A photodetector turns that movement into a
voltage, and software turns the voltage into a recognised word. The proof of
concept recognises the spoken digits **0–9** and answers **"unknown"** when the
input is noise, silence or not a digit.

A normal microphone sits next to the laser path as a reference channel, so the
two can be compared live on the same dashboard.

## 2. Hardware chain

Source: team poster, `docs/laser_mic_poster.png`.

| Stage | Part |
|---|---|
| Light source | 650 nm laser |
| Vibrating surface | glass side panel of an aquarium |
| Detector | OPT101 photodetector |
| Amplifier | MAX9814 (modified for the laser channel) |
| ADC | PCM1808 stereo, 48 kHz, 12.288 MHz oscillator |
| Computer | NVIDIA Jetson Orin Nano Super |
| Alignment | Del-Tron precision positioning stages |

The ADC is stereo: **channel 0 = standard microphone, channel 1 = laser**
(`signal_dashboard2.py`, `signal_backend.py`).

## 3. Signal path in software

```
ADC samples (laser channel)
  -> band-pass 200–3800 Hz, 4th-order Butterworth, zero-phase   (removes 60 Hz hum)
  -> enhancement: DC removal, spectral subtraction, auto-gain   (src/enhance.py)
  -> word detection: energy gate, one decision per word         (signal_backend.py)
  -> preprocessing: resample to 8 kHz, centre on the word, 1 s  (src/preprocess.py)
  -> features: 40-band mel spectrogram in dB, 40 x 63 picture   (src/features.py)
  -> CNN -> 11 scores (digits 0–9 + unknown)                    (src/model.py)
  -> temperature scaling + confidence threshold                 (src/calibration.py, src/predict.py)
  -> digit or "unknown" shown on the dashboard
```

Why the band-pass matters: about 96 % of the raw laser signal is low-frequency
mains hum; speech is only visible after filtering (Exp 6 in `EXPERIMENTS.md`,
measured on the Jetson with `scripts/test_daq_signal.py`).

Feature settings (`src/config.py`): 8 kHz sample rate, 1 s clips, FFT 256,
hop 128, 40 mel bands.

## 4. The models

Two classifiers are defined in `src/model.py`:

- **DigitCNN** (laser channel and half of the ensemble). Three 3×3 convolution
  blocks (16, 32, 64 filters) with batch normalisation and ReLU, max-pooling
  after the first two, adaptive average pooling to 4×4, dropout, then one linear
  layer 1024 → 11. **34,795 parameters.** It treats the mel spectrogram as a
  picture.
- **DigitLSTM**. Two-layer bidirectional LSTM, 128 hidden units, on MFCC
  sequences (13 coefficients, optionally with deltas), last time step → linear
  layer. It treats the clip as a time sequence.

The standard-microphone tile averages both models (ensemble, `src/predict.py`).
The laser tile uses only the CNN fine-tuned on laser audio (`LMML_LASER_MODEL`).

"Unknown" is decided two ways: an eleventh trained class, and a confidence
threshold tuned on validation data after temperature calibration.

Full layer-by-layer detail: `docs/laser_cnn_model_details.pdf`.

## 5. Data

| Data | Size | Used for |
|---|---|---|
| Google Speech Commands v0.02 + Free Spoken Digit Dataset | 44,804 clips (Kaggle superset) | base training |
| Team microphone recordings through the PCM1808 | small | fine-tuning, device check |
| Physics-simulated laser clips (`scripts/physics_laser_sim.py`) | 3,500 – 9,800 per run | pre-adapting to laser sound |
| **Real laser recordings**, 8 sessions, October – November 2026 | 801 scored clips | final fine-tune and held-out test |

The real laser recordings were made with `scripts/record_daq_wav.py --channel
laser` on the Jetson. They are **not in this repository** (`data/raw/` is
ignored by git); they live on the Jetson.

The simulator models the physical chain: surface resonance (mass-spring-damper
modes), knife-edge optics, shot and electronic noise, 60/120 Hz interference,
AC coupling, amplifier bandwidth and ADC clipping.

## 6. Training, stage by stage

1. **Base training (Kaggle T4 GPU).** CNN and LSTM trained on the public
   datasets with augmentation (gain, added noise, time shift, speed change,
   SpecAugment), label smoothing 0.1, learning-rate reduction on plateau and
   early stopping on validation loss.
2. **Honest evaluation.** Early results used a random clip split, which put the
   same speakers in training and test. From Exp 4 on, splits are grouped by
   speaker and 473 duplicate files are removed first (`src/splits.py`).
3. **Simulated-laser fine-tune (Sprint 8).** A reference CNN was fine-tuned on
   simulated laser audio from training speakers only, with a clean-audio control
   and three seeds.
4. **Real-laser fine-tune (Jetson, November).** `scripts/finetune.py` runs every
   laser clip through the same band-pass and enhancement as the live dashboard,
   then fine-tunes with Adam (learning rate 1e-3, batch 32), 3× oversampling of
   laser clips, and replay of 150 base clips per class so the model does not
   forget ordinary speech. The run is rejected if base accuracy drops by more
   than 3 points. Final model: `results/jetson_nov18/best_cnn_laser_ls1e3_e30.pt`
   (best epoch 14).

## 7. Results

### Microphone audio, unseen speakers

| Result | Number | Source · device |
|---|---|---|
| Shipped Kaggle models, **leaky split** | LSTM 93.7 %, CNN 94.4 %, ensemble 95.7 % digits | `EXPERIMENTS.md` Exp 1 · Kaggle T4 |
| Best honest CNN | 93.8 % overall, 95.2 % digits, 80.8 % unknown rejected | Exp 4 · Kaggle T4 |
| 5-fold cross-validation, CNN, 8 kHz | 92.4 % ± 0.5 overall, 93.6 % ± 0.4 digits | Exp 5 · Kaggle T4 |

### Simulated laser audio, unseen speakers

| Result | Number | Source · device |
|---|---|---|
| Reference CNN, never saw laser audio | 53.7 % digits | Exp 7, `results/sprint8/` · cloud container CPU |
| After simulated-laser fine-tune | 80.5 % digits (clean audio 89.1 → 91.5 %) | same |
| Fine-tune minus update-matched control, 3 seeds, validation only | +10.7 to +14.6 points | `results/sprint8_followup/SEED_AND_CONTROL_RESULTS.md` · cloud container CPU |

### Real laser recordings

160 held-out clips out of 801 (641 used for fine-tuning), seed 42, plain
arg-max with no confidence threshold. Source:
`results/jetson_nov11/confusion_real_laser_*_heldout.json`. Device: Jetson Orin
Nano Super, CPU, 18 November 2026.

| Model | Held-out accuracy |
|---|---|
| Simulation-only fine-tune (`oct13`) | 31.9 % (51/160) |
| First real-laser fine-tune (`team`) | 51.2 % (82/160) |
| `team_e30` | 57.5 % (92/160) |
| `team_e45` | 61.9 % (99/160) |
| `lr1e3` | 74.4 % (119/160) |
| **`ls1e3_e30` (final)** | **81.9 % (131/160)** |

Chance is 10 %. The step from 31.9 % to 81.9 % came from training on real laser
recordings processed exactly like the live path, not from a larger network.

### Speed

Features 0.5 ms and CNN 0.65 ms per clip in PyTorch, 0.15 ms with ONNX Runtime
(`EXPERIMENTS.md`, deployment section · CPU in the development container, not
the Jetson).

## 8. Limits — read before quoting the numbers

- The 160 held-out laser clips come from the **same speakers and sessions** as
  the training clips. 81.9 % is not a new-speaker or new-day result.
- The model was selected using those held-out clips across several runs, so the
  figure is optimistic. A fresh test set was not recorded.
- No tally of live dashboard predictions was recorded, so there is no measured
  live accuracy.
- On 18 November the laser channel read a flat RMS of about 0.63 with no
  response to speech (`scripts/test_daq_signal.py`, Jetson), while the
  microphone channel responded normally. This is a hardware fault, not a model
  fault, and it was not resolved.
- Rejection of real non-digit speech is weak (55–82 % depending on model and
  seed, Sprint 8 validation).
- Simulated-laser numbers from before Sprint 8 were produced with a simulator
  bug (a start-up click) and are not comparable with later ones.

## 9. Live dashboard

`signal_dashboard2.py` (PyQt5 + pyqtgraph) shows both channels' waveforms and a
prediction tile for each. `signal_backend.py` reads the ADC, detects words and
calls the models. Useful switches: `LMML_LASER_BANDPASS`,
`LMML_LASER_SILENCE_RMS`, `LMML_LASER_WORD_MODE`, `LMML_LASER_MODEL`.
Setup on the Jetson: `docs/linux_jetson_setup.md`. Run on a laptop microphone:
see the README quick start.

## 10. Repository map

| Path | Contents |
|---|---|
| `src/` | config, preprocessing, enhancement, features, models, training, evaluation, prediction, calibration, splits |
| `scripts/` | recording, fine-tuning, laser confusion matrices, simulator, cross-validation, threshold tuning, export, Sprint 8 tooling |
| `signal_dashboard*.py`, `signal_backend.py` | live dashboard |
| `models/` | base LSTM and CNN checkpoints |
| `results/jetson_nov11/`, `results/jetson_nov18/` | real-laser confusion matrices and fine-tuned checkpoints |
| `results/sprint8*/` | simulation study, seed and control runs, packaging |
| `notebooks/`, `kaggle_*/` | Kaggle training notebooks and outputs |
| `docs/` | experiment log, hardware contract, model PDF, presentation notes, showcase PDF, explainer video, poster |

## 11. Timeline

| When | What |
|---|---|
| July 2026 | Pipeline built on public audio: LSTM, CNN, ensemble; first dashboard |
| September | Kaggle training; models shipped to the Jetson (27 September) |
| September – October | Speaker-grouped splits, cross-validation, 8 vs 16 kHz study; first laser session (12 October); band-pass fix on the laser channel |
| Early November | Sprint 8 simulation study, simulator bug fix, replay harness |
| 11–18 November | Real laser recordings, staged fine-tunes, 81.9 % held-out |
| 19–21 November | Poster, presentation, public write-up |

## 12. Open work

1. Find the cause of the flat laser channel (block the beam and watch the
   reading to separate an optical fault from an electrical one).
2. Copy the real laser recordings off the Jetson; they exist in one place only.
3. Record a fresh test set with new speakers on a new day and score the final
   model once.
4. Record a live tally (for example 50 spoken digits) on the dashboard.
5. Add more real non-digit speech to improve "unknown" rejection.
6. Raise the laser's speech-band signal-to-noise ratio (battery power, shared
   ground, lower receiver gain, beam on the detector edge).
