import os
import random
import shutil

RAW_DIR = "data/raw"
TRAIN_DIR = "data/train"
TEST_DIR = "data/test"

SPLIT_RATIO = 0.8  # 80% train, 20% test


def ensure_dirs():
    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(TEST_DIR, exist_ok=True)


def split_class(class_name):
    src_dir = os.path.join(RAW_DIR, class_name)
    train_dst = os.path.join(TRAIN_DIR, class_name)
    test_dst = os.path.join(TEST_DIR, class_name)

    os.makedirs(train_dst, exist_ok=True)
    os.makedirs(test_dst, exist_ok=True)

    wavs = [f for f in os.listdir(src_dir) if f.endswith(".wav")]
    random.shuffle(wavs)

    split_idx = int(len(wavs) * SPLIT_RATIO)
    train_files = wavs[:split_idx]
    test_files = wavs[split_idx:]

    print(f"{class_name}: {len(train_files)} train, {len(test_files)} test")

    for fname in train_files:
        shutil.move(os.path.join(src_dir, fname), os.path.join(train_dst, fname))

    for fname in test_files:
        shutil.move(os.path.join(src_dir, fname), os.path.join(test_dst, fname))


def main():
    ensure_dirs()

    classes = [d for d in os.listdir(RAW_DIR) if os.path.isdir(os.path.join(RAW_DIR, d))]

    print("Splitting dataset 80:20...\n")
    for cls in classes:
        split_class(cls)

    print("\nDone! Train/test split created.")
    print(f"Train dir: {TRAIN_DIR}")
    print(f"Test dir:  {TEST_DIR}")


if __name__ == "__main__":
    main()
