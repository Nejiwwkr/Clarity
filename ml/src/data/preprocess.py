"""
Preprocess images and labels for YOLO training.

Steps:
  1. Resize images to uniform size (640x640)
  2. Normalize labels
  3. Organize into YOLO directory structure
  4. Generate dataset.yaml

Output:
  data/processed/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    ├── labels/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── dataset.yaml
"""

import argparse
import shutil
import yaml
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def resize_and_pad(image: np.ndarray, target_size: int = 640) -> tuple[np.ndarray, float]:
    """Resize image to target_size with letterbox padding.

    Returns:
        (padded_image, scale_factor)
    """
    h, w = image.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Letterbox padding
    padded = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    pad_w = (target_size - new_w) // 2
    pad_h = (target_size - new_h) // 2
    padded[pad_h : pad_h + new_h, pad_w : pad_w + new_w] = resized

    return padded, scale, pad_w, pad_h


def rescale_label(
    label_line: str,
    orig_w: int,
    orig_h: int,
    target_size: int,
    scale: float,
    pad_w: int,
    pad_h: int,
) -> str:
    """Adjust YOLO label coordinates for resized/padded image."""
    parts = label_line.strip().split()
    if len(parts) != 5:
        return label_line

    class_id, cx, cy, bw, bh = parts
    cx, cy, bw, bh = map(float, (cx, cy, bw, bh))

    # Denormalize to original pixel coords
    cx_px = cx * orig_w
    cy_px = cy * orig_h
    bw_px = bw * orig_w
    bh_px = bh * orig_h

    # Apply resize scale
    cx_px = cx_px * scale + pad_w
    cy_px = cy_px * scale + pad_h
    bw_px = bw_px * scale
    bh_px = bh_px * scale

    # Renormalize to target_size
    cx = cx_px / target_size
    cy = cy_px / target_size
    bw = bw_px / target_size
    bh = bh_px / target_size

    return f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def create_dataset_yaml(
    output_dir: Path,
    class_names: list[str],
):
    """Create dataset.yaml for YOLO training."""
    data = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(class_names)},
        "nc": len(class_names),
    }

    yaml_path = output_dir / "dataset.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    print(f"[+] dataset.yaml: {yaml_path}")
    return yaml_path


def preprocess(
    raw_dir: str = "data/raw",
    label_dir: str = "data/annotations",
    output_dir: str = "data/processed",
    target_size: int = 640,
    val_split: float = 0.15,
    test_split: float = 0.10,
):
    raw_dir = Path(raw_dir)
    label_dir = Path(label_dir)
    output_dir = Path(output_dir)

    # Collect all images with labels
    images = list(raw_dir.rglob("*"))
    images = [
        p
        for p in images
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and (label_dir / f"{p.stem}.txt").exists()
    ]

    if not images:
        print(f"[-] No labeled images found")
        return

    print(f"[*] Found {len(images)} labeled images")

    # Shuffle and split
    rng = np.random.default_rng(42)
    rng.shuffle(images)

    n_val = int(len(images) * val_split)
    n_test = int(len(images) * test_split)

    splits = {
        "train": images[n_val + n_test :],
        "val": images[:n_val],
        "test": images[n_val : n_val + n_test],
    }

    # Create dirs
    for split in ["train", "val", "test"]:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Process
    for split_name, split_images in splits.items():
        print(f"[*] Processing {split_name}: {len(split_images)} images")

        for img_path in tqdm(split_images, desc=split_name):
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            orig_h, orig_w = img.shape[:2]
            processed_img, scale, pad_w, pad_h = resize_and_pad(img, target_size)

            # Save processed image
            out_img = output_dir / "images" / split_name / img_path.name
            cv2.imwrite(str(out_img), processed_img, [cv2.IMWRITE_JPEG_QUALITY, 90])

            # Transform labels
            label_path = label_dir / f"{img_path.stem}.txt"
            if not label_path.exists():
                continue

            out_txt = output_dir / "labels" / split_name / f"{img_path.stem}.txt"
            with open(label_path) as f_in, open(out_txt, "w") as f_out:
                for line in f_in:
                    new_line = rescale_label(
                        line, orig_w, orig_h, target_size, scale, pad_w, pad_h
                    )
                    f_out.write(new_line + "\n")

    # Extract class names from labels
    class_names = set()
    for label_path in label_dir.glob("*.txt"):
        for line in label_path.read_text().strip().split("\n"):
            if line:
                class_names.add(line.split()[0])
    sorted_classes = [str(i) for i in sorted(map(int, class_names))]

    # Create dataset.yaml — use sequential IDs
    custom_classes = [
        "crosswalk", "curb", "stair", "blind_guide",
        "construction_barrier", "speed_bump", "pothole",
        "door", "escalator", "elevator", "ramp",
    ]
    create_dataset_yaml(output_dir, custom_classes)

    print(f"\n[+] Done! Processed {len(images)} images into {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Preprocess data for YOLO training")
    parser.add_argument("--raw", default="data/raw", help="Raw images directory")
    parser.add_argument("--labels", default="data/annotations", help="Labels directory")
    parser.add_argument("--output", default="data/processed", help="Output directory")
    parser.add_argument("--imgsz", type=int, default=640, help="Target image size")
    args = parser.parse_args()

    preprocess(args.raw, args.labels, args.output, args.imgsz)


if __name__ == "__main__":
    main()
