import os
import glob
import torch
from torch.utils.data import Dataset
from src.features import load_audio, mel_spectrogram

import numpy as np

def pad_or_trim(mel, max_len=128):
    """
    mel: numpy array [n_mels, time]
    max_len: docelowa liczba ramek czasowych
    """
    if mel.shape[1] < max_len:
        # pad right
        pad_width = max_len - mel.shape[1]
        mel = np.pad(mel, ((0, 0), (0, pad_width)), mode='constant')
    else:
        # trim
        mel = mel[:, :max_len]
    return mel



class SpeechCommandsDataset(Dataset):
    def __init__(self, root_dir, classes, transform=None):
        self.root_dir = root_dir
        self.classes = classes
        self.class_to_idx = {cls: i for i, cls in enumerate(classes)}
        self.transform = transform

        self.files = []
        for cls in classes:
            pattern = os.path.join(root_dir, cls, "*.wav")
            self.files.extend(glob.glob(pattern))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]

        label_name = path.split("/")[-2]
        label = self.class_to_idx[label_name]

        audio = load_audio(path)
        mel = mel_spectrogram(audio)
        mel = pad_or_trim(mel, max_len=128)

        mel = torch.tensor(mel).float().unsqueeze(0)

        if self.transform:
            mel = self.transform(mel)

        return mel, label
