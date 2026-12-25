"""Check the directory layout expected by the 53-class training scripts."""

from pathlib import Path


def verify_dataset(data_path="data"):
    train_labels = None
    for split in ("train", "valid", "test"):
        folder = Path(data_path) / split
        if not folder.is_dir():
            print(f"Missing directory: {folder}")
            return False

        labels = {p.name for p in folder.iterdir() if p.is_dir()}
        if len(labels) != 53:
            print(f"Expected 53 class folders in {folder}, found {len(labels)}.")
            return False
        if split == "train":
            train_labels = labels
        elif labels != train_labels:
            print(f"Class names differ from train in {folder}: {sorted(labels ^ train_labels)}")
            return False

        total = 0
        for label in sorted(labels):
            images = sum(
                1 for p in (folder / label).iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
            if not images:
                print(f"No JPG or PNG images in {folder / label}")
                return False
            total += images
        print(f"{split}: {len(labels)} classes, {total} images")
    return True


if __name__ == "__main__":
    raise SystemExit(0 if verify_dataset() else 1)
