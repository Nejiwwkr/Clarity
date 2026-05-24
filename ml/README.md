# Clarity ML

Model training, data pipeline, and ONNX export for Clarity app.

## Quick Start (Export Pretrained YOLO → ONNX)

```bash
# Install
pip install -r requirements.txt

# Download YOLO11n pretrained weights → export ONNX
python -m src.export_yolo --model yolo11n.pt --imgsz 320

# Output: models/yolo11n_ncnn_model/  (for Android NCNN integration)
```

No data needed. YOLO11n (COCO 80 classes) works immediately for common obstacles (people, cars, traffic lights, etc.).

## Pipeline Overview

```
collect.py → label.py → preprocess.py → train_yolo.py → evaluate.py
 ①拍照/视频    ②自动标注    ③统一尺寸+分集    ④增量训练       ⑤评测
  data/raw/    data/annotations/  data/processed/  models/         runs/
```

### ① Collect
```bash
# Record video on phone, copy to PC, extract frames:
python -m src.data.collect --video street.mp4 --class crosswalk --fps 2

# Or view collection guide:
python -m src.data.collect --guide
```

### ② Semi-automatic Labeling (using Qwen-VL as teacher)
```bash
export DASHSCOPE_API_KEY="sk-..."
python -m src.data.label --input data/raw --output data/annotations
```

### ③ Preprocess
```bash
python -m src.data.preprocess --raw data/raw --labels data/annotations
```

### ④ Train (incremental, freezes backbone)
```bash
python -m src.train.train_yolo --data data/processed/dataset.yaml --epochs 100
```

### ⑤ Evaluate
```bash
python -m src.evaluate.evaluate --model models/custom_yolo/train/weights/best.pt
python -m src.evaluate.evaluate --compare  # pretrained vs custom side-by-side
```

## Directory Structure

```
ml/
├── src/
│   ├── export_yolo.py          # YOLO → ONNX 导出
│   ├── config/
│   │   └── classes.yaml        # 类别定义
│   ├── data/
│   │   ├── collect.py          # 数据采集
│   │   ├── label.py            # 自动标注
│   │   └── preprocess.py       # 预处理
│   ├── train/
│   │   └── train_yolo.py       # 增量训练
│   └── evaluate/
│       └── evaluate.py         # 评测
├── data/
│   ├── raw/                    # 原始照片/帧
│   ├── annotations/            # YOLO .txt 标注
│   └── processed/              # 预处理后（训练用）
├── models/                     # 导出的 ONNX/.pt
├── runs/                       # 评测结果
├── pyproject.toml
├── requirements.txt
└── README.md
```
