import sounddevice as sd
import numpy as np
import torch
import collections
import time

from src.model import KeywordCNN_Lite
from src.features import mel_spectrogram

CLASSES = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]

SAMPLE_RATE = 16000
FRAME_SIZE = 1600
BUFFER_SIZE = 16000
ENERGY_THRESHOLD = 0.02
CONF_THRESHOLD = 0.7

def vad_is_speech(frame):
    energy = np.mean(frame ** 2)
    return energy > ENERGY_THRESHOLD

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # --- DIAGNOSTYKA URZĄDZEŃ AUDIO ---
    print("\n=== AUDIO DEVICES ===")
    try:
        print(sd.query_devices())
    except Exception as e:
        print("Nie mogę pobrać listy urządzeń audio:", e)

    # --- SPRAWDZAMY DOMYŚLNE URZĄDZENIE ---
    try:
        default_in = sd.default.device[0]
        print(f"\nDomyślne urządzenie wejściowe: {default_in}")
    except:
        print("\nBrak domyślnego urządzenia wejściowego!")

    # --- ŁADOWANIE MODELU ---
    model = KeywordCNN_Lite(num_classes=len(CLASSES))
    model.load_state_dict(torch.load("models/model.pth", map_location=device))
    model.to(device)
    model.eval()

    buffer = collections.deque(maxlen=BUFFER_SIZE)
    callback_counter = 0

    def audio_callback(indata, frames, time_info, status):
        nonlocal callback_counter
        callback_counter += 1
        buffer.extend(indata[:, 0])

    # --- PRÓBA OTWARCIA STREAMU ---
    print("\n=== OTWIERAM STREAM ===")
    try:
        stream = sd.InputStream(
            channels=1,
            samplerate=SAMPLE_RATE,
            blocksize=FRAME_SIZE,
            callback=audio_callback
        )
        print("Stream otwarty poprawnie.")
    except Exception as e:
        print("BŁĄD: Nie mogę otworzyć streamu audio!")
        print("Powód:", e)
        print("\nPrawdopodobnie nie masz mikrofonu lub sterownik audio nie działa.")
        return

    print("\nNasłuchuję... (jeśli nic się nie dzieje → brak mikrofonu)")

    with stream:
        last_debug = time.time()

        while True:
            time.sleep(0.01)

            # --- DIAGNOSTYKA CO 1 SEKUNDĘ ---
            if time.time() - last_debug > 1:
                print(f"[DEBUG] callback={callback_counter}, buffer={len(buffer)}")
                if callback_counter == 0:
                    print("UWAGA: Callback nie działa → brak mikrofonu lub brak danych audio.")
                last_debug = time.time()

            if len(buffer) < FRAME_SIZE:
                continue

            frame = np.array(list(buffer)[-FRAME_SIZE:])

            if not vad_is_speech(frame):
                continue

            if len(buffer) < BUFFER_SIZE:
                continue

            audio_1s = np.array(list(buffer)[-BUFFER_SIZE:])
            mel = mel_spectrogram(audio_1s)
            mel = torch.tensor(mel, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

            with torch.no_grad():
                logits = model(mel)
                probs = torch.softmax(logits, dim=1)[0]
                conf, pred = torch.max(probs, dim=0)

            if conf.item() < CONF_THRESHOLD:
                continue

            print(f"Keyword: {CLASSES[pred.item()]} (conf={conf.item():.2f})")
            time.sleep(0.5)

if __name__ == "__main__":
    main()
