import os
import urllib.request
import tarfile

URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
TARGET_DIR = "data/raw"
ARCHIVE_PATH = os.path.join(TARGET_DIR, "speech_commands_v0.02.tar.gz")

os.makedirs(TARGET_DIR, exist_ok=True)

print("Downloading dataset...")
urllib.request.urlretrieve(URL, ARCHIVE_PATH)

print("Unpacking...")
with tarfile.open(ARCHIVE_PATH, "r:gz") as tar:
    tar.extractall(TARGET_DIR)

os.remove(ARCHIVE_PATH)
print("Ready — data in data/raw/")
