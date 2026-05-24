"""
Data collection tools for custom obstacle classes.

Strategies:
1. Phone capture — take photos manually covering varied angles/lighting
2. Video frame extraction — record short clips, extract frames
3. Web scrape fallback — download curated images as supplement

Output: raw images → data/raw/{class_name}/*.jpg
"""

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


RAW_DIR = Path("data/raw")


def extract_frames_from_video(
    video_path: str,
    output_dir: str,
    class_name: str,
    fps: int = 2,
    min_area: int = 50000,
) -> int:
    """Extract frames from video, deduplicating near-identical frames."""
    output_dir = Path(output_dir) / class_name
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = max(1, int(video_fps // fps))

    prev_frame = None
    saved = 0
    frame_idx = 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pbar = tqdm(total=total_frames, desc=f"Extracting {class_name}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape

            if h * w < min_area:
                frame_idx += 1
                pbar.update(1)
                continue

            # Dedup: skip if too similar to previous frame
            if prev_frame is not None:
                diff = cv2.absdiff(gray, prev_frame).mean()
                if diff < 15:
                    frame_idx += 1
                    pbar.update(1)
                    continue

            out_path = output_dir / f"{class_name}_{saved:04d}.jpg"
            cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            prev_frame = gray
            saved += 1

        frame_idx += 1
        pbar.update(1)

    cap.release()
    pbar.close()
    print(f"[+] Saved {saved} frames to {output_dir}")
    return saved


def organize_collected_images(source_dir: str, target_dir: str = str(RAW_DIR)):
    """Organize loose images into class-named subdirectories for labeling."""
    source = Path(source_dir)
    target = Path(target_dir)

    for img_path in source.glob("*"):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        # Try to infer class from filename prefix
        class_name = img_path.stem.split("_")[0]
        class_dir = target / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, class_dir / img_path.name)

    print(f"[+] Organized images into {target}")


def print_collection_guide():
    """Print practical tips for the class definitions."""
    guide = """
=== Data Collection Guide ===

Target classes (each needs 200-300 images):
  crosswalk, curb, stair, blind_guide,
  construction_barrier, speed_bump,
  pothole, door, escalator, elevator, ramp

Tips for good data:
  1. Vary lighting: daylight, dusk, night, indoor
  2. Vary distance: 1m, 3m, 10m
  3. Vary angle: straight, side, top-down
  4. Vary background: street, park, building, subway
  5. Include occlusions: partially blocked, crowded scenes
  6. Smartphone camera is good enough (12MP+)
  7. Chinese urban scenes are preferred (blind_guide etc.)

Suggested workflow:
  a. Take 30-50 photos per class manually on your commute
  b. Record 30s videos of each scene type
  c. Run: python -m src.data.collect --video path/to/video.mp4 --class crosswalk
  d. Review and remove blurry / duplicate frames
"""
    print(guide)


def main():
    parser = argparse.ArgumentParser(description="Data collection tools")
    parser.add_argument("--video", help="Path to video file for frame extraction")
    parser.add_argument("--class", dest="class_name", help="Class name for extracted frames")
    parser.add_argument("--fps", type=int, default=2, help="Extraction rate (frames/sec)")
    parser.add_argument("--organize", help="Directory of loose images to organize")
    parser.add_argument("--guide", action="store_true", help="Print collection guide")

    args = parser.parse_args()

    if args.guide:
        print_collection_guide()
    elif args.video and args.class_name:
        extract_frames_from_video(args.video, RAW_DIR, args.class_name, args.fps)
    elif args.organize:
        organize_collected_images(args.organize)
    else:
        parser.print_help()
        print()
        print_collection_guide()


if __name__ == "__main__":
    main()
