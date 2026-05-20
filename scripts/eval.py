import os
import sys
import random
import torch
import datetime

from src.model import KeywordCNN_Lite
from src.features import load_audio, mel_spectrogram


CLASSES = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
MAX_PER_CLASS = 500  # limit plików na klasę
OUTPUT_DIR = "outputs"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "eval_metrics.txt")


def load_model(model_path, device):
    model = KeywordCNN_Lite(num_classes=len(CLASSES))
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def preprocess(path):
    audio = load_audio(path)
    mel = mel_spectrogram(audio)
    mel = torch.tensor(mel, dtype=torch.float32)
    mel = mel.unsqueeze(0).unsqueeze(0)
    return mel


def predict(model, mel, device):
    mel = mel.to(device)
    with torch.no_grad():
        logits = model(mel)
        probs = torch.softmax(logits, dim=1)
        pred_idx = probs.argmax(dim=1).item()
    return pred_idx


def evaluate(model, raw_data_folder, device):
    total = 0
    correct = 0
    per_class_counts = {}

    for cls in CLASSES:
        class_dir = os.path.join(raw_data_folder, cls)
        if not os.path.isdir(class_dir):
            continue

        print(f"Evaluating class: {cls}")

        wavs = [f for f in os.listdir(class_dir) if f.endswith(".wav")]
        random.shuffle(wavs)
        wavs = wavs[:MAX_PER_CLASS]

        class_total = 0
        class_correct = 0

        for fname in wavs:
            path = os.path.join(class_dir, fname)
            mel = preprocess(path)
            pred = predict(model, mel, device)

            total += 1
            class_total += 1
            if CLASSES[pred] == cls:
                correct += 1
                class_correct += 1

        per_class_counts[cls] = {"total": class_total, "correct": class_correct}

    acc = correct / total if total > 0 else 0
    return acc, correct, total, per_class_counts


def ensure_output_dir():
    if not os.path.isdir(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR, exist_ok=True)


def write_results(acc, correct, total, per_class_counts):
    ensure_output_dir()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    header = f"\n--- Eval run at {timestamp} ---\n"
    summary = f"Samples: {total}\nCorrect: {correct}\nAccuracy: {acc:.4f}\n"
    per_class_lines = []
    for cls, stats in per_class_counts.items():
        per_class_lines.append(f"{cls}: {stats['correct']}/{stats['total']}\n")

    with open(OUTPUT_FILE, "a") as f:
        f.write(header)
        f.write(summary)
        f.write("Per-class results:\n")
        for line in per_class_lines:
            f.write(line)
        f.write("\n")


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.eval data/raw")
        return

    raw_folder = sys.argv[1]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    model = load_model("models/model.pth", device)

    acc, correct, total, per_class_counts = evaluate(model, raw_folder, device)

    print("\n--- FINAL RESULTS ---")
    print(f"Samples: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {acc:.4f}")

    write_results(acc, correct, total, per_class_counts)
    print(f"Results appended to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
