import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import time
import os

from src.dataset import SpeechCommandsDataset
from src.model import KeywordCNN_Lite  # use the lightweight model


def train_one_epoch(model, loader, criterion, optimizer, device, epoch_idx, total_epochs):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    num_batches = len(loader)

    print(f"\nStarting epoch {epoch_idx+1}/{total_epochs}")
    print(f"Total batches: {num_batches}")
    start_time = time.time()

    for batch_idx, (mel, labels) in enumerate(loader):
        mel = mel.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(mel)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * mel.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

        # Log every 200 batches
        if batch_idx % 200 == 0:
            print(f"Batch {batch_idx}/{num_batches} | loss={loss.item():.4f}")

    epoch_time = time.time() - start_time
    print(f"Finished epoch {epoch_idx+1} in {epoch_time:.1f} seconds")

    return total_loss / total, correct / total


def train_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    CLASSES = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]

    print("Loading dataset...")
    train_dataset = SpeechCommandsDataset(
        root_dir=os.path.join(os.path.dirname(__file__), "..", "data", "train"),
        classes=CLASSES
    )

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    print(f"Dataset loaded: {len(train_dataset)} samples, {len(train_loader)} batches")

    print("Creating model...")
    model = KeywordCNN_Lite(num_classes=len(CLASSES)).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    EPOCHS = 4

    print("Starting training...\n")

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            epoch_idx=epoch, total_epochs=EPOCHS
        )
        print(f"Epoch {epoch+1}/{EPOCHS} | loss={train_loss:.4f} | acc={train_acc:.4f}")

    print("\nSaving model...")
    save_path = os.path.join(os.path.dirname(__file__), "..", "models", "model.pth")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")
