"""
Incremental YOLO training for custom obstacle classes.

Usage:
  # Default: train custom classes on top of YOLO11n
  python -m src.train.train_yolo

  # Full training with all options
  python -m src.train.train_yolo \
      --data data/processed/dataset.yaml \
      --model yolo11n.pt \
      --epochs 100 \
      --imgsz 640 \
      --batch 16 \
      --output models/custom_yolo
"""

import argparse
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Install ultralytics: pip install ultralytics")


def train(
    data_yaml: str,
    model_name: str = "yolo11n.pt",
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    lr0: float = 0.005,
    freeze: int = 10,
    output_dir: str = "models/custom_yolo",
    device: str = "cpu",
):
    """Incremental training: freeze backbone, fine-tune head on custom classes.

    Args:
        data_yaml: Path to dataset.yaml
        model_name: Pretrained YOLO model (yolo11n.pt, etc.)
        epochs: Total training epochs
        imgsz: Input image size
        batch: Batch size
        lr0: Initial learning rate
        freeze: Number of backbone layers to freeze (10 = freeze backbone)
        output_dir: Output directory for trained weights
        device: Device (cpu, 0 for GPU)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[*] Loading pretrained model: {model_name}")
    model = YOLO(model_name)

    print(f"[*] Training on: {data_yaml}")
    print(f"    epochs={epochs}, imgsz={imgsz}, batch={batch}")
    print(f"    lr0={lr0}, freeze_backbone_layers={freeze}")

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        lr0=lr0,
        freeze=freeze,
        device=device,
        project=str(output_dir),
        name="train",
        exist_ok=True,
        patience=20,
        save=True,
        save_period=10,
        val=True,
        plots=True,
    )

    print(f"[+] Training complete!")
    print(f"[+] Best model: {output_dir}/train/weights/best.pt")
    print(f"[+] Last model: {output_dir}/train/weights/last.pt")

    # Export best model to ONNX
    best_pt = output_dir / "train" / "weights" / "best.pt"
    if best_pt.exists():
        model = YOLO(str(best_pt))
        onnx_path = model.export(format="onnx", imgsz=imgsz, simplify=True)
        print(f"[+] ONNX export: {onnx_path}")

        fp16_path = model.export(format="onnx", imgsz=imgsz, simplify=True, half=True)
        print(f"[+] fp16 ONNX: {fp16_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Train custom YOLO for obstacle detection")
    parser.add_argument("--data", default="data/processed/dataset.yaml", help="dataset.yaml")
    parser.add_argument("--model", default="yolo11n.pt", help="Pretrained YOLO model")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--lr0", type=float, default=0.005, help="Initial learning rate")
    parser.add_argument("--freeze", type=int, default=10, help="Freeze backbone layers")
    parser.add_argument("--output", default="models/custom_yolo", help="Output directory")
    parser.add_argument("--device", default="cpu", help="Device (cpu or 0 for GPU)")
    args = parser.parse_args()

    train(
        data_yaml=args.data,
        model_name=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr0,
        freeze=args.freeze,
        output_dir=args.output,
        device=args.device,
    )


if __name__ == "__main__":
    main()
