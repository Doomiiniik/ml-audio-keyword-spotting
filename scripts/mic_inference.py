import sounddevice as sd
import numpy as np
import torch
import os

from src.model import KeywordCNN_Lite
from src.features import mel_spectrogram

CLASSES = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]

SAMPLE_RATE = 16000
DURATION = 1.0  # seconds


def record_audio():
    print("Nagrywam 1 sekundę... Powiedz coś.")
    audio = sd.rec(int(SAMPLE_RATE * DURATION), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    audio = audio.flatten()
    return audio


def preprocess(audio):
    mel = mel_spectrogram(audio)
    mel = torch.tensor(mel, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    return mel


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    model_path = os.path.join("models", "model.pth")
    model = KeywordCNN_Lite(num_classes=len(CLASSES))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    while True:
        audio = record_audio()
        mel = preprocess(audio).to(device)

        with torch.no_grad():
            logits = model(mel)
            pred = torch.softmax(logits, dim=1).argmax().item()

        print(f"Predykcja: {CLASSES[pred]}\n")


if __name__ == "__main__":
    main()
