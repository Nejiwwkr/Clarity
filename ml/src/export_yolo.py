"""
Export YOLO11n from ultralytics pretrained weights to ONNX format.

Usage:
    python -m src.export_yolo
    python -m src.export_yolo --model yolo11n.pt --imgsz 320
"""

import argparse
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Install ultralytics: pip install ultralytics")


def export_to_onnx(
    model_name: str = "yolo11n.pt",
    imgsz: int = 320,
    output_dir: str = "models",
    simplify: bool = True,
) -> Path:
    """Export YOLO pretrained model to ONNX format.

    Args:
        model_name: YOLO model name (yolo11n.pt, yolo11s.pt, etc.)
        imgsz: Input image size (smaller = faster on mobile)
        output_dir: Where to save the ONNX file
        simplify: Whether to apply ONNX simplifier

    Returns:
        Path to the exported ONNX file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[*] Loading pretrained {model_name} ...")
    model = YOLO(model_name)

    print(f"[*] Exporting to ONNX (imgsz={imgsz}, simplify={simplify}) ...")
    export_path = model.export(
        format="onnx",
        imgsz=imgsz,
        simplify=simplify,
        half=False,  # fp32 for now; fp16 later for mobile
    )

    print(f"[+] Exported to: {export_path}")

    # Show file size
    size_mb = Path(export_path).stat().st_size / (1024 * 1024)
    print(f"[+] Model size: {size_mb:.1f} MB")

    return Path(export_path)


def export_fp16_onnx(model_name: str = "yolo11n.pt", output_dir: str = "models") -> Path:
    """Export fp16 quantized ONNX for mobile (smaller, faster)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[*] Loading {model_name} ...")
    model = YOLO(model_name)

    print("[*] Exporting fp16 ONNX ...")
    export_path = model.export(
        format="onnx",
        imgsz=320,
        simplify=True,
        half=True,
    )
    print(f"[+] fp16 model: {export_path}")
    return Path(export_path)


def main():
    parser = argparse.ArgumentParser(description="Export YOLO to ONNX")
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO model name")
    parser.add_argument("--imgsz", type=int, default=320, help="Input image size")
    parser.add_argument("--output", default="models", help="Output directory")
    parser.add_argument(
        "--fp16", action="store_true", help="Also export fp16 quantized version"
    )
    args = parser.parse_args()

    onnx_path = export_to_onnx(args.model, args.imgsz, args.output)

    print(f"\n[INFO] Test with ONNX Runtime:")
    print(f"  python -c \"import onnxruntime as ort; ")
    print(f"  sess = ort.InferenceSession('{onnx_path}'); ")
    print(f"  print('Inputs:', [(i.name, i.shape) for i in sess.get_inputs()])\"")

    if args.fp16:
        export_fp16_onnx(args.model, args.output)


if __name__ == "__main__":
    main()
