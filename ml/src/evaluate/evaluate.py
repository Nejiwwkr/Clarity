"""
Evaluate trained YOLO model on test set and visualize results.

Usage:
  # Evaluate ONNX model on test set
  python -m src.evaluate.evaluate --model models/custom_yolo.pt --data data/processed

  # Compare pretrained vs custom model
  python -m src.evaluate.evaluate --compare
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Install ultralytics: pip install ultralytics")


def evaluate_model(
    model_path: str,
    data_dir: str = "data/processed",
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
):
    """Run evaluation on test set and print metrics."""
    model = YOLO(model_path)
    test_images = list(Path(data_dir).rglob("images/test/*"))

    if not test_images:
        print("[-] No test images found")
        return

    results = model.predict(
        source=[str(p) for p in test_images],
        conf=conf_thresh,
        iou=iou_thresh,
        save=True,
        project="runs/eval",
        name="test",
    )

    print(f"\n[+] Evaluated {len(results)} images")
    print(f"[+] Results saved to runs/eval/test")

    # Print per-class stats
    class_counts = {}
    for r in results:
        if r.boxes is not None:
            for cls_id in r.boxes.cls:
                cls_name = r.names[int(cls_id)]
                class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

    print("\n[*] Detections per class:")
    for cls_name, count in sorted(class_counts.items(), key=lambda x: -x[1]):
        print(f"  {cls_name}: {count}")

    return results


def compare_models(
    baseline: str = "yolo11n.pt",
    custom: str = "models/custom_yolo/train/weights/best.pt",
    data_dir: str = "data/processed",
    sample_count: int = 20,
):
    """Side-by-side comparison of pretrained vs custom model."""
    model_base = YOLO(baseline)
    model_custom = YOLO(custom)

    test_images = list(Path(data_dir).rglob("images/test/*"))[:sample_count]

    for img_path in tqdm(test_images, desc="Comparing"):
        img = cv2.imread(str(img_path))

        results_base = model_base(img, verbose=False)
        results_custom = model_custom(img, verbose=False)

        # Draw baseline detections
        img_base = img.copy()
        if results_base[0].boxes is not None:
            for box in results_base[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_name = results_base[0].names[int(box.cls[0])]
                cv2.rectangle(img_base, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(img_base, cls_name, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        # Draw custom detections
        img_custom = img.copy()
        if results_custom[0].boxes is not None:
            for box in results_custom[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_name = results_custom[0].names[int(box.cls[0])]
                cv2.rectangle(img_custom, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img_custom, cls_name, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # Side-by-side
        comparison = np.hstack([img_base, img_custom])
        out_dir = Path("runs/compare")
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / img_path.name), comparison)

    print(f"[+] Comparison saved to runs/compare/")


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO model")
    parser.add_argument("--model", help="Model path (.pt or .onnx)")
    parser.add_argument("--data", default="data/processed", help="Test data directory")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold")
    parser.add_argument("--compare", action="store_true", help="Compare pretrained vs custom")
    args = parser.parse_args()

    if args.compare:
        compare_models(data_dir=args.data)
    elif args.model:
        evaluate_model(args.model, args.data, args.conf, args.iou)
    else:
        print("[-] Provide --model or --compare")


if __name__ == "__main__":
    main()
