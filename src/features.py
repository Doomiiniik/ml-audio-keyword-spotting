import librosa
import numpy as np

def load_audio(path, sr=16000):
    audio, _ = librosa.load(path, sr=sr)
    return audio

def mel_spectrogram(audio, sr=16000, n_mels=64, n_fft=1024, hop_length=256):
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db
