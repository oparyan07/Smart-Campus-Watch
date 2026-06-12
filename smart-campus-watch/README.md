# 🎥 Smart Campus Watch
### Real-Time Multi-Object Safety & Activity Monitoring System

A CPU-friendly, edge-deployable computer vision system that analyzes live camera feeds to monitor safety compliance, crowd density, and unattended objects — all in one interactive dashboard.

---

## ✨ Features

| Module | Description |
|---|---|
| 🧠 **Object Detection** | YOLOv8-based detection of people, vehicles, bags, helmets, ID cards |
| 🦺 **PPE Compliance Checker** | Flags individuals without helmets / ID badges |
| 🔥 **Crowd Density Heatmap** | OpenCV heatmap overlay showing congestion zones over time |
| 📦 **Unattended Object Alert** | Detects stationary bags/objects left for >N seconds |
| 📊 **Live Dashboard** | Streamlit app showing live feed, counts, alerts, and analytics graphs |
| ⚡ **Edge Optimized** | ONNX/OpenVINO export for CPU-only real-time inference |

---

## 🗂️ Project Structure

```
smart-campus-watch/
├── data/
│   ├── raw/                  # Original collected videos/images
│   ├── annotated/            # Annotated data (Roboflow/CVAT exports)
│   └── processed/            # Train/val/test split (YOLO format)
├── models/                    # Trained weights (.pt, .onnx)
├── src/
│   ├── detection.py           # YOLOv8 inference wrapper
│   ├── tracker.py              # Object tracking (for unattended object logic)
│   ├── heatmap.py               # Crowd density heatmap generator
│   ├── ppe_checker.py            # PPE / ID compliance logic
│   ├── alerts.py                  # Alert generation & logging
│   └── utils.py                    # Shared helper functions
├── scripts/
│   ├── train.py                # Training script (Ultralytics)
│   ├── evaluate.py             # Precision/Recall/F1/mAP evaluation
│   ├── export_model.py         # Export to ONNX/OpenVINO
│   ├── benchmark_fps.py         # CPU inference FPS benchmark
│   └── split_dataset.py         # Train/val/test splitting + augmentation
├── dashboard/
│   └── app.py                  # Streamlit dashboard
├── configs/
│   └── data.yaml                # Dataset config for YOLO training
├── deploy/aws/
│   ├── setup_ec2.sh            # EC2 environment setup script
│   └── s3_sync.py               # Upload logs/clips to S3
├── outputs/
│   ├── logs/                    # Alert + analytics logs
│   ├── alerts/                  # Saved alert frames
│   └── clips/                   # Saved video clips of incidents
├── notebooks/
│   └── eda.ipynb                # Exploratory data analysis
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Clone & setup environment
git clone <your-repo-url>
cd smart-campus-watch
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Run the live dashboard (uses webcam by default)
streamlit run dashboard/app.py

# 3. Train on custom dataset
python scripts/train.py --data configs/data.yaml --epochs 50

# 4. Evaluate model
python scripts/evaluate.py --weights models/best.pt

# 5. Export for CPU inference
python scripts/export_model.py --weights models/best.pt --format onnx
```

---

## 📋 Skills Demonstrated (Mapped to JD)

- ✅ Python fundamentals, OOP module design
- ✅ Deep learning concepts: CNN backbone (YOLOv8), loss curves, overfitting checks
- ✅ OpenCV: heatmaps, drawing, video I/O, frame differencing for object tracking
- ✅ Object detection framework: Ultralytics YOLOv8
- ✅ Dataset pipeline: loading, cleaning, splitting, augmentation (Albumentations)
- ✅ Evaluation metrics: Precision, Recall, F1, mAP@0.5
- ✅ Linux development & shell scripting
- ✅ YOLOv8 / Ultralytics hands-on
- ✅ Annotation tools: Roboflow / CVAT / LabelImg export formats supported
- ✅ AWS S3 + EC2 deployment scripts
- ✅ Git version control with structured commits
- ✅ Edge deployment: ONNX export + CPU benchmark

---

## 🛣️ Roadmap / Milestones (for portfolio storytelling)

1. **Milestone 1** — Dataset collection & annotation (Roboflow)
2. **Milestone 2** — Baseline YOLOv8 training + evaluation report
3. **Milestone 3** — PPE compliance + heatmap modules
4. **Milestone 4** — Unattended object detection logic
5. **Milestone 5** — Streamlit dashboard integration
6. **Milestone 6** — CPU optimization (ONNX/OpenVINO) + benchmark
7. **Milestone 7** — AWS deployment (EC2 + S3 logging)

---

## 📄 License
MIT
