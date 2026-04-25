# SentioVision 🧠

Real-time facial emotion detection — FastAPI + TensorFlow + OpenCV.

**Model:** CNN trained on FER2013 (7 emotions)  
**Repo:** https://github.com/DandaSriKavya1911/Sentiovision  
**HuggingFace model:** https://huggingface.co/SriKavyaDanda/Sentiovision-model

---

## Quick Start (Local)

> **Requirement:** Python 3.11, global install (NOT venv — Device Guard blocks venv DLLs on this machine)

### Step 1 — Install dependencies

```bash
pip install "pydantic==1.10.21" "fastapi==0.103.2" "numpy==1.26.4" \
    "opencv-python==4.10.0.84" "tensorflow==2.15.0" \
    "uvicorn[standard]==0.30.1" "python-multipart==0.0.9" \
    "Pillow==10.3.0" "aiofiles==23.2.1" "websockets==12.0"
```

### Step 2 — Run

```bash
cd sentiovision
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000

> **Note:** On first launch the server auto-downloads `emotion_model.h5` (~33 MB) from HuggingFace Hub. This takes ~30 seconds depending on your connection.

---

## Docker

```bash
docker-compose up --build
```

---

## API

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Web UI |
| `/api/status` | GET | Model load status, TF version |
| `/api/predict` | POST | Predict from uploaded image (multipart form) |
| `/ws/stream` | WS | Binary JPEG frames → JSON predictions |

### `/api/predict` example

```bash
curl -X POST http://localhost:8000/api/predict \
  -F "file=@face.jpg"
```

Response:
```json
{
  "has_face": true,
  "face_count": 1,
  "emotion": {
    "emotion": "happy",
    "confidence": 87.3,
    "emoji": "😊",
    "color": "#f59e0b",
    "box": {"x": 120, "y": 80, "w": 160, "h": 160},
    "probabilities": {
      "angry": 1.2, "disgust": 0.4, "fear": 0.8,
      "happy": 87.3, "neutral": 6.1, "sad": 2.5, "surprise": 1.7
    }
  },
  "faces": [{"x": 120, "y": 80, "w": 160, "h": 160}]
}
```

---

## Project Structure

```
sentiovision/
├── main.py                  # FastAPI backend
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── models/
│   ├── emotion_model.h5     # auto-downloaded from HuggingFace
│   └── class_indices.json
├── templates/
│   └── index.html           # UI
└── static/
    ├── css/style.css
    └── js/app.js
```

## Emotions Detected

| Emotion | Emoji |
|---|---|
| Angry | 😠 |
| Disgust | 🤢 |
| Fear | 😨 |
| Happy | 😊 |
| Neutral | 😐 |
| Sad | 😢 |
| Surprise | 😲 |
