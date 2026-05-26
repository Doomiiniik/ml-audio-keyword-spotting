# Keyword Spotting — Educational Project (CPU‑only)

This repository contains a **simple, educational implementation of a keyword‑spotting system**. 
The goal of this project is **not** to achieve state‑of‑the‑art accuracy, but to **understand how speech processing works end‑to‑end**:

- how raw audio is captured 
- how mel‑spectrograms are computed 
- how a small CNN can classify short audio clips 
- how real‑time inference works 
- how to detect when someone is speaking (VAD) 
- how to build a clean ML project from scratch 

Everything here is intentionally **lightweight**, **CPU‑friendly**, and **easy to read**.

This is a *learning project*, not a benchmark.

---

## Features

- Custom PyTorch dataset for audio files 
- Mel‑spectrogram feature extraction 
- Lightweight CNN classifier (`KeywordCNN_Lite`) 
- Training & evaluation scripts 
- Real‑time inference from microphone 
- Streaming mode with:
  - 100 ms audio frames 
  - energy‑based VAD 
  - 1‑second sliding window 
  - confidence thresholding 
- Clean project structure (`src/` + `scripts/`) 

---

## Why this project exists

This project was created to **understand the mechanics of speech processing**, not to maximize accuracy.

Specifically:

- trained **on CPU only** 
- **no hyperparameter tuning** 
- **no Optuna / Ray Tune / grid search** 
- simple defaults 
- focus on clarity, not performance 

The purpose was to learn:

- how audio is recorded 
- how mel‑spectrograms behave 
- how a CNN reacts to speech 
- how real‑time inference works 
- how to detect speech activity 
- how keyword spotting works internally 

---

## Model

A very small convolutional network:

- ~100k parameters 
- trained on 1‑second mel‑spectrograms 
- 10 keyword classes 
- designed for demonstration, not accuracy 

The simplicity is intentional — the goal is to understand the pipeline.

---

## Real‑Time Pipeline

The streaming mode works like this:

→ [continuous audio stream]
→ [100 ms frames]
→ [VAD: is someone speaking?]
→ if NO → ignore
→ if YES → collect 1 second of audio
→ [mel-spectrogram]
→ [CNN prediction]
→ if confidence < 0.7 → ignore
→ else → return keyword


This is a minimal version of what real keyword‑spotting systems do.

---

## What this project is NOT

- not SOTA 
- not optimized 
- not GPU‑trained 
- not tuned 
- not production‑ready 
- not meant to compete with Google Speech Commands baselines 

This is a **learning tool**, not a product.

---

## What I learned

- how to structure an ML project 
- how to work with raw audio 
- how mel‑spectrograms are computed 
- how to build a small CNN for audio 
- how to run inference in real time 
- how to implement a simple VAD 
- how to debug audio streams 
- how keyword spotting works internally 

---

## Running the project

### Training


`python3 -m scripts.train`


### Evaluation

`python3 -m scripts.eval`


### Real‑time inference (microphone required)

`python3 -m scripts.mic_streaming`


---

## Final note

This project was built **to understand the process**, not to polish metrics. 
It is intentionally simple, transparent, and CPU‑friendly — a clean demonstration of how keyword spotting works from end to end.

