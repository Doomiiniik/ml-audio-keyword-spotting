import torch
import numpy as np
import os

from src.model import KeywordCNN_Lite
from src.features import load_audio, mel_spectrogram


CLASSES = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]


def load_model(model_path, device):
    model = KeywordCNN_Lite(num_classes=len(CLASSES))
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def preprocess(path):
    # 1) Wczytaj audio tak jak w treningu
    audio = load_audio(path)  # numpy array 1D

    # 2) Zrób mel-spectrogram tak jak w treningu
    mel = mel_spectrogram(audio)

    # 3) Zamień na tensor i dodaj wymiary
    mel = torch.tensor(mel, dtype=torch.float32)
    mel = mel.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]

    return mel


def predict(model, mel, device):
    mel = mel.to(device)

    with torch.no_grad():
        logits = model(mel)
        probs = torch.softmax(logits, dim=1)
        pred_idx = probs.argmax(dim=1).item()

    return pred_idx, probs[0][pred_idx].item()


import sys

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    model_path = os.path.join("models", "model.pth")
    model = load_model(model_path, device)

    if len(sys.argv) < 2:
        print("Usage: python -m scripts.inference <path_to_wav>")
        return

    audio_path = sys.argv[1]
    print("Using audio file:", audio_path)

    mel = preprocess(audio_path)
    pred_idx, confidence = predict(model, mel, device)

    print(f"Prediction: {CLASSES[pred_idx]} (confidence: {confidence:.4f})")



if __name__ == "__main__":
    main()
