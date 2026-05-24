"""
Semi-automatic labeling pipeline.

Uses Qwen VL API as a "teacher model" to generate initial YOLO labels,
then formats them for human review.

Pipeline:
  raw images → Qwen VL auto-label → YOLO .txt + visual review.html

Usage:
  # Set API key first:
  export DASHSCOPE_API_KEY="sk-..."

  # Auto-label all images in data/raw/:
  python -m src.data.label --input data/raw --output data/annotations

  # Launch review server:
  python -m src.data.label --review data/annotations --serve
"""

import argparse
import json
import base64
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def auto_label_image(
    image_path: Path,
    target_classes: list[str],
    api_key: str | None = None,
) -> list[dict]:
    """Use Qwen-VL to detect custom-class objects and return bbox labels.

    Returns:
        List of {class_name, x_center, y_center, width, height}
        where coordinates are normalized to [0, 1].
    """
    from openai import OpenAI

    client = OpenAI(
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

    base64_image = encode_image(str(image_path))
    classes_str = ", ".join(target_classes)

    response = client.chat.completions.create(
        model="qwen3-vl-plus",
        messages=[
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"You are a YOLO annotation assistant. "
                            f"Detect ONLY these classes: {classes_str}. "
                            f"Return a JSON array of objects with format: "
                            f'{{"class_name": str, "x_center": float, '
                            f'"y_center": float, "width": float, "height": float}} '
                            f"All coordinates normalized to [0,1]. "
                            f"If nothing detected, return []. "
                            f"Return ONLY the JSON array, no other text."
                        ),
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        },
                    },
                    {
                        "type": "text",
                        "text": "Detect objects in this image.",
                    },
                ],
            },
        ],
    )

    text = response.choices[0].message.content.strip()
    # Clean markdown fences if present
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return []


def save_yolo_label(
    labels: list[dict],
    image_path: Path,
    output_dir: Path,
    class_to_id: dict[str, int],
):
    """Save labels in YOLO format (one .txt file per image)."""
    txt_path = output_dir / f"{image_path.stem}.txt"
    lines = []
    for obj in labels:
        class_id = class_to_id.get(obj["class_name"])
        if class_id is None:
            continue
        line = (
            f"{class_id} {obj['x_center']:.6f} "
            f"{obj['y_center']:.6f} {obj['width']:.6f} {obj['height']:.6f}"
        )
        lines.append(line)

    txt_path.write_text("\n".join(lines) + "\n" if lines else "")
    return len(lines)


def generate_review_html(
    image_dir: Path,
    label_dir: Path,
    output_path: Path = Path("data/review.html"),
):
    """Generate an HTML page to visually review labels."""
    images = sorted(image_dir.glob("*"))
    html_parts = [
        "<html><body style='font-family:sans-serif;'>",
        "<h2>Label Review</h2>",
        "<p>Green boxes = auto-labeled. "
        "Use LabelImg to fix mistakes.</p>",
        "<hr>",
    ]

    for img_path in images:
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        txt_path = label_dir / f"{img_path.stem}.txt"
        if not txt_path.exists():
            continue

        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]

        with open(txt_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                _, cx, cy, bw, bh = map(float, parts)
                x1 = int((cx - bw / 2) * w)
                y1 = int((cy - bh / 2) * h)
                x2 = int((cx + bw / 2) * w)
                y2 = int((cy + bh / 2) * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        out_img = output_path.parent / f"_review_{img_path.name}"
        cv2.imwrite(str(out_img), img)
        html_parts.append(
            f"<div style='margin:20px 0;'>"
            f"<p>{img_path.name}</p>"
            f"<img src='{out_img.name}' style='max-width:800px;border:1px solid #ccc;'>"
            f"</div>"
        )

    html_parts.append("</body></html>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(html_parts))
    print(f"[+] Review page: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Semi-automatic labeling")
    parser.add_argument("--input", default="data/raw", help="Input image directory")
    parser.add_argument("--output", default="data/annotations", help="Output labels dir")
    parser.add_argument("--review", help="Generate review HTML from existing labels")
    parser.add_argument("--serve", action="store_true", help="Start review server")
    parser.add_argument("--api-key", help="DashScope API key")
    args = parser.parse_args()

    # Class definitions
    custom_classes = [
        "crosswalk", "curb", "stair", "blind_guide",
        "construction_barrier", "speed_bump", "pothole",
        "door", "escalator", "elevator", "ramp",
    ]
    class_to_id = {name: idx for idx, name in enumerate(custom_classes)}

    if args.review:
        generate_review_html(
            Path(args.review) / ".." / "raw",
            Path(args.review),
        )
        if args.serve:
            import http.server
            import socketserver

            port = 8000
            handler = http.server.SimpleHTTPRequestHandler
            with socketserver.TCPServer(("", port), handler) as httpd:
                print(f"[*] Review server: http://localhost:{port}/data/review.html")
                httpd.serve_forever()
        return

    # Auto-label
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    images = list(input_dir.rglob("*"))
    images = [
        p
        for p in images
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]

    if not images:
        print(f"[-] No images found in {input_dir}")
        return

    api_key = args.api_key or __import__("os").environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        print("[-] Set DASHSCOPE_API_KEY or pass --api-key")
        return

    from openai import OpenAI

    client = OpenAI(
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

    total_labels = 0
    for img_path in tqdm(images, desc="Auto-labeling"):
        if (output_dir / f"{img_path.stem}.txt").exists():
            continue

        labels = auto_label_image(img_path, custom_classes, client, api_key)
        n = save_yolo_label(labels, img_path, output_dir, class_to_id)
        total_labels += n

    print(f"[+] Generated {total_labels} labels for {len(images)} images")

    # Generate review HTML
    generate_review_html(input_dir, output_dir)


if __name__ == "__main__":
    main()
