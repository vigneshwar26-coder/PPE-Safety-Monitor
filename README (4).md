# 🦺 PPE Safety Monitor

> Real-time Personal Protective Equipment detection and worker compliance tracking using YOLOv8 + Streamlit.

---

## 📌 Overview

PPE Safety Monitor is a deep learning–based computer vision system that detects PPE equipment on construction site workers in real time. It tracks individual workers across video frames, scores their compliance, and highlights missing safety gear — all through a sleek, dark-themed Streamlit dashboard.

**Key capabilities:**
- Detects helmet, vest, boots, and gloves (and their violations)
- Tracks each worker with a stable ID across frames (no "ghost workers")
- Assigns a weighted risk score per worker (HIGH / MEDIUM / SAFE)
- Works on both images and videos
- Downloadable annotated output

---

## 🖥️ Demo

| Feature | Description |
|---|---|
| 📹 Video mode | Upload an MP4/AVI, process frame-by-frame, download annotated output |
| 🖼️ Image mode | Upload a single image and get instant PPE analysis |
| 📊 Dashboard | Live worker cards, risk badges, PPE scores per item |

---

## 🗂️ Project Structure

```
PPE_PROJECT/
├── app.py                  # Streamlit UI + StableTracker (v3)
├── ppe.py                  # PPEDetector class — core detection engine
├── deepsort.py             # Lightweight IoU + Kalman tracker (no external deepSORT needed)
├── ppe_best.pt             # Trained YOLOv8 model weights
├── bytetrack_ppe.yaml      # ByteTrack config (optional)
├── requirements.txt        # Python dependencies
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/PPE_PROJECT.git
cd PPE_PROJECT
```

### 2. Create a virtual environment

```bash
python -m venv ppe_env
# Windows
ppe_env\Scripts\activate
# Linux / macOS
source ppe_env/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** Requires Python 3.10+. GPU (CUDA) is optional but recommended for faster inference.

---

## 🚀 Running the App

```bash
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

---

## 🧠 How It Works

### Detection
- Uses a custom-trained **YOLOv8** model (`ppe_best.pt`) fine-tuned on construction site imagery.
- Detects 9 classes: `person`, `helmet`, `no-helmet`, `vest`, `no-vest`, `boots`, `no-boot`, `gloves`, `NO-Gloves`.

### Tracking (StableTracker v3)
The tracker in `app.py` solves the "ghost worker" problem with a two-stage matching strategy:

| Stage | Method | Catches |
|---|---|---|
| Stage 1 | IoU ≥ threshold | Normal overlapping boxes |
| Stage 2 | Centre-distance ≤ `max_dist_ratio × height` | Shifted/partially occluded boxes |

Additional stability features:
- **Min-hits gate** — new tracks only appear after 3 confirmed frames (kills false positives)
- **Velocity prediction** — lost tracks extrapolate position so fast-moving workers re-match correctly
- **max_lost = 300 frames (~12s)** — generous occlusion window before a track is dropped

### Risk Scoring
Each worker gets a weighted compliance score from their rolling PPE detection history:

| PPE Item | Weight | Reason |
|---|---|---|
| ⛑️ Helmet | 40% | Head injuries are most fatal |
| 🦺 Vest | 25% | Visibility critical on sites |
| 🥾 Boots | 20% | Foot/crush injury prevention |
| 🧤 Gloves | 15% | Hand protection |

| Risk Level | Score | Visual |
|---|---|---|
| ✅ SAFE | 75–100% | Green |
| ⚠️ MEDIUM | 50–74% | Orange |
| 🚨 HIGH | 0–49% | Red |

---

## 🛠️ Tuning Guide

| Problem | Fix |
|---|---|
| Too many ghost workers | Increase **Min Hits** to 4–5 |
| Workers getting new IDs | Increase **Max Lost Frames** (450–600) or **Stage-2 Distance Ratio** |
| Two workers merging into one | Decrease **Stage-2 Distance Ratio** to 0.4–0.5 |
| PPE scores showing `?` | Lower **Confidence threshold** to 0.25 |
| Fast-moving workers losing ID | Increase **Stage-2 Distance Ratio** to 1.2–1.5 |

All these are adjustable from the Streamlit sidebar in real time.

---

## 📦 Requirements

```
ultralytics>=8.0.0
torch>=2.0.0
torchvision>=0.15.0
opencv-python>=4.8.0
Pillow>=10.0.0
numpy>=1.24.0
streamlit>=1.28.0
albumentations>=1.3.0
filterpy>=1.4.5
scipy>=1.10.0
PyYAML>=6.0
matplotlib>=3.7.0
```

---

## 📁 Model

The model `ppe_best.pt` is a YOLOv8 model trained on a custom PPE dataset. Place it in the project root before running. If you have a different model path, update `MODEL_PATH` in `app.py`.

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you'd like to change.

---

## 📄 License

This project is for educational and research use. See `LICENSE` for details.

---

## 👤 Author

Built by **Vigneshwar** — PPE Safety Monitor v3
