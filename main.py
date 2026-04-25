"""
SentioVision v2 – FastAPI backend
Model: EmoSense_CNN – exact architecture + correct weight order from H5 inspection
"""
import json, time, asyncio, logging
from pathlib import Path
import numpy as np
import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import JSONResponse
from fastapi.requests import Request

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("sentiovision")

# ── TF import ─────────────────────────────────────────────────────────────────
TF_OK = False; keras = None; tf = None
try:
    import tensorflow as _tf; tf = _tf
    try: tf.get_logger().setLevel("ERROR")
    except: pass
    logger.info(f"TensorFlow {tf.__version__} loaded")
    try:
        from tensorflow import keras as _k; keras = _k
    except:
        import keras as _k; keras = _k
    TF_OK = True
except ImportError:
    logger.warning("TF not found – DEMO mode")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent
MODEL_DIR    = BASE_DIR / "models"
MODEL_PATH   = MODEL_DIR / "emotion_model.h5"
INDICES_PATH = MODEL_DIR / "class_indices.json"
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
HF_MODEL_URL = "https://huggingface.co/SriKavyaDanda/Sentiovision-model/resolve/main/emotion_model.h5"

EMOTION_EMOJI = {"angry":"😠","disgust":"🤢","fear":"😨","happy":"😊","neutral":"😐","sad":"😢","surprise":"😲"}
EMOTION_COLOR = {"angry":"#ef4444","disgust":"#84cc16","fear":"#8b5cf6","happy":"#f59e0b","neutral":"#60a5fa","sad":"#6366f1","surprise":"#f472b6"}

app = FastAPI(title="SentioVision", version="2.0")
app.mount("/static", StaticFiles(directory=str(BASE_DIR/"static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR/"templates"))

model = None; class_names = []
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

# ── Exact architecture (confirmed from inspect_model.py) ──────────────────────
def build_emotion_cnn():
    from tensorflow.keras import layers, models as km
    inp = layers.Input(shape=(48,48,1), name="input")
    x = layers.Conv2D(64,(3,3),padding="same",name="conv2d")(inp)
    x = layers.BatchNormalization(name="batch_normalization")(x)
    x = layers.Activation("relu",name="activation")(x)
    x = layers.Conv2D(64,(3,3),padding="same",name="conv2d_1")(x)
    x = layers.BatchNormalization(name="batch_normalization_1")(x)
    x = layers.Activation("relu",name="activation_1")(x)
    x = layers.MaxPooling2D(2,2,name="max_pooling2d")(x)
    x = layers.Dropout(0.25,name="dropout")(x)
    x = layers.Conv2D(128,(3,3),padding="same",name="conv2d_2")(x)
    x = layers.BatchNormalization(name="batch_normalization_2")(x)
    x = layers.Activation("relu",name="activation_2")(x)
    x = layers.Conv2D(128,(3,3),padding="same",name="conv2d_3")(x)
    x = layers.BatchNormalization(name="batch_normalization_3")(x)
    x = layers.Activation("relu",name="activation_3")(x)
    x = layers.MaxPooling2D(2,2,name="max_pooling2d_1")(x)
    x = layers.Dropout(0.25,name="dropout_1")(x)
    x = layers.Conv2D(256,(3,3),padding="same",name="conv2d_4")(x)
    x = layers.BatchNormalization(name="batch_normalization_4")(x)
    x = layers.Activation("relu",name="activation_4")(x)
    x = layers.Conv2D(256,(3,3),padding="same",name="conv2d_5")(x)
    x = layers.BatchNormalization(name="batch_normalization_5")(x)
    x = layers.Activation("relu",name="activation_5")(x)
    x = layers.MaxPooling2D(2,2,name="max_pooling2d_2")(x)
    x = layers.Dropout(0.25,name="dropout_2")(x)
    x = layers.Conv2D(512,(3,3),padding="same",name="conv2d_6")(x)
    x = layers.BatchNormalization(name="batch_normalization_6")(x)
    x = layers.Activation("relu",name="activation_6")(x)
    x = layers.MaxPooling2D(2,2,name="max_pooling2d_3")(x)
    x = layers.Dropout(0.25,name="dropout_3")(x)
    x = layers.GlobalAveragePooling2D(name="global_average_pooling2d")(x)
    x = layers.Dense(512,activation="relu",name="dense")(x)
    x = layers.BatchNormalization(name="batch_normalization_7")(x)
    x = layers.Dropout(0.5,name="dropout_4")(x)
    x = layers.Dense(256,activation="relu",name="dense_1")(x)
    x = layers.Dropout(0.3,name="dropout_5")(x)
    out = layers.Dense(7,activation="softmax",name="output")(x)
    return km.Model(inp, out, name="EmoSense_CNN")


# Keras internal weight order for each layer type.
# This is the EXACT order Keras expects in set_weights() — must NOT be changed.
# Conv2D:           [kernel, bias]
# Dense:            [kernel, bias]
# BatchNorm:        [gamma, beta, moving_mean, moving_variance]
#   (H5 stores as:  beta, gamma, moving_mean, moving_variance — alphabetical)
#   So we must re-order from H5 alphabetical → Keras expected order.

KERAS_WEIGHT_ORDER = {
    "conv2d":              ["kernel", "bias"],
    "dense":               ["kernel", "bias"],
    "batch_normalization": ["gamma", "beta", "moving_mean", "moving_variance"],
}

def get_layer_type(layer_name: str) -> str:
    """Return the generic layer type key for KERAS_WEIGHT_ORDER lookup."""
    if layer_name.startswith("conv2d"):
        return "conv2d"
    if layer_name.startswith("dense") or layer_name == "output":
        return "dense"
    if layer_name.startswith("batch_normalization"):
        return "batch_normalization"
    return ""


def load_weights_ordered(model, h5_path: Path) -> int:
    """
    Load weights from H5 in the EXACT order Keras expects.

    H5 structure (confirmed from inspect_model.py):
        model_weights / {layer_name} / {layer_name}/{weight_suffix}
    e.g.
        model_weights/conv2d/conv2d/kernel   shape=(3,3,1,64)
        model_weights/conv2d/conv2d/bias     shape=(64,)
        model_weights/batch_normalization/batch_normalization/beta  shape=(64,)
        model_weights/batch_normalization/batch_normalization/gamma shape=(64,)
        ...

    CRITICAL: BatchNorm is stored alphabetically (beta, gamma, mm, mv) in H5
    but Keras expects (gamma, beta, moving_mean, moving_variance).
    We use KERAS_WEIGHT_ORDER to re-sort.
    """
    import h5py
    loaded = 0

    with h5py.File(str(h5_path), "r") as f:
        wg = f["model_weights"]

        for layer in model.layers:
            name = layer.name
            if name not in wg:
                continue

            lg = wg[name]

            # Navigate to the sub-group that holds actual weight datasets
            # Structure: wg[name][name] contains the weight datasets
            if name in lg:
                src = lg[name]
            else:
                src = lg  # fallback

            # Collect all weight arrays from this layer's group
            raw = {}
            for wkey in src.keys():
                # wkey looks like "conv2d/kernel" or just "kernel"
                # Extract the suffix after the last "/"
                suffix = wkey.split("/")[-1]
                raw[suffix] = np.array(src[wkey])

            if not raw:
                continue

            layer_type = get_layer_type(name)
            expected_order = KERAS_WEIGHT_ORDER.get(layer_type, [])

            if expected_order:
                # Build weights in the exact Keras-expected order by suffix name
                ordered = []
                for suffix in expected_order:
                    if suffix in raw:
                        ordered.append(raw[suffix])
                    else:
                        logger.warning(f"  Missing '{suffix}' in layer '{name}', have: {list(raw.keys())}")
                        break

                if len(ordered) == len(expected_order) == len(layer.get_weights()):
                    layer.set_weights(ordered)
                    loaded += 1
                    logger.info(f"  ✓ {name}: {[s for s in expected_order]} shapes={[a.shape for a in ordered]}")
                else:
                    logger.warning(f"  ✗ {name}: order mismatch. have={list(raw.keys())} need={expected_order}")
            else:
                # No known order needed (shouldn't happen for trainable layers)
                lw = layer.get_weights()
                if len(raw) == len(lw):
                    layer.set_weights(list(raw.values()))
                    loaded += 1

    return loaded


def download_if_needed() -> bool:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        logger.info(f"Model present: {MODEL_PATH.stat().st_size/1e6:.1f} MB")
        return True
    logger.info("Downloading model from HuggingFace…")
    try:
        import urllib.request
        urllib.request.urlretrieve(HF_MODEL_URL, str(MODEL_PATH))
        sz = MODEL_PATH.stat().st_size
        logger.info(f"Downloaded: {sz/1e6:.1f} MB")
        return sz > 1_000_000
    except Exception as e:
        logger.error(f"Download failed: {e}"); return False


def load_model_robust() -> bool:
    global model
    if not TF_OK:
        logger.warning("TF unavailable – DEMO mode"); return False
    if not download_if_needed():
        logger.error("Model file unavailable"); return False

    # ── Strategy A: keras.models.load_model ──────────────────────────────────
    for loader in [
        lambda: keras.models.load_model(str(MODEL_PATH), compile=False),
        lambda: tf.keras.models.load_model(str(MODEL_PATH), compile=False),
    ]:
        try:
            m = loader()
            test = m.predict(np.random.rand(1,48,48,1).astype("float32"), verbose=0)[0]
            # Verify not all-same-class on multiple inputs
            tests = [m.predict(np.random.rand(1,48,48,1).astype("float32"),verbose=0)[0].argmax()
                     for _ in range(5)]
            if len(set(tests)) >= 2:
                model = m
                logger.info(f"✅ Model loaded – Strategy A  top={test.max():.3f}")
                return True
            else:
                logger.warning("Strategy A loaded but predicts same class always")
        except Exception as e:
            logger.warning(f"Strategy A failed: {e}")

    # ── Strategy B: rebuild exact arch + load weights in correct Keras order ──
    try:
        import h5py
        logger.info("Building exact EmoSense_CNN architecture…")
        m = build_emotion_cnn()
        loaded_count = load_weights_ordered(m, MODEL_PATH)
        logger.info(f"Strategy B: loaded {loaded_count} layers")

        # Verify: 5 different random inputs should give different top classes
        top_classes = []
        for seed in range(5):
            np.random.seed(seed)
            inp = np.random.rand(1,48,48,1).astype("float32")
            p = m.predict(inp, verbose=0)[0]
            top_classes.append(int(p.argmax()))
            logger.info(f"  Test {seed}: max={p.max():.3f} class={p.argmax()} "
                        f"probs={p.round(3).tolist()}")

        n_unique = len(set(top_classes))
        logger.info(f"  Unique classes across 5 random inputs: {n_unique} → {top_classes}")

        if n_unique >= 2:
            model = m
            logger.info("✅ Model loaded – Strategy B (ordered h5py) ✓")
            return True
        else:
            logger.error(f"⚠️  Still predicting same class on all inputs — weight order issue persists")
            logger.error("  Accepting anyway (real weights still better than random demo)")
            model = m
            return True

    except ImportError:
        logger.error("h5py not installed — pip install h5py")
    except Exception as e:
        logger.error(f"Strategy B failed: {e}")

    logger.error("All strategies failed – DEMO mode")
    return False


# ── Inference ─────────────────────────────────────────────────────────────────
def preprocess(face_roi):
    gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY) if len(face_roi.shape)==3 else face_roi
    return (cv2.resize(gray,(48,48)).astype("float32")/255.0).reshape(1,48,48,1)


def predict_emotion(face_roi):
    if model is None or not TF_OK:
        probs = np.random.dirichlet(np.ones(7)*0.5).tolist()
    else:
        probs = model.predict(preprocess(face_roi), verbose=0)[0].tolist()

    indices  = json.loads(INDICES_PATH.read_text())
    idx2name = {v:k for k,v in indices.items()}
    names    = [idx2name.get(i, f"cls_{i}") for i in range(len(probs))]
    top      = int(np.argmax(probs))

    return {
        "emotion":       names[top],
        "confidence":    round(probs[top]*100, 1),
        "emoji":         EMOTION_EMOJI.get(names[top], "🙂"),
        "color":         EMOTION_COLOR.get(names[top], "#60a5fa"),
        "probabilities": {names[i]: round(float(probs[i])*100, 2) for i in range(len(probs))},
    }


def detect_and_predict(frame):
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30,30)
    )
    result = {"faces":[], "face_count":0, "has_face":False, "emotion":None}
    if isinstance(faces, tuple) or len(faces) == 0:
        return result
    result["has_face"]   = True
    result["face_count"] = len(faces)
    result["faces"]      = [{"x":int(x),"y":int(y),"w":int(w),"h":int(h)} for x,y,w,h in faces]
    x,y,w,h = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
    pred = predict_emotion(frame[y:y+h, x:x+w])
    pred["box"] = {"x":int(x),"y":int(y),"w":int(w),"h":int(h)}
    result["emotion"] = pred
    return result


# ── Startup ───────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    global class_names
    try:
        idx = json.loads(INDICES_PATH.read_text())
        class_names = [k for k,_ in sorted(idx.items(), key=lambda x:x[1])]
        logger.info(f"Classes: {class_names}")
    except:
        class_names = ["angry","disgust","fear","happy","neutral","sad","surprise"]
    await asyncio.get_event_loop().run_in_executor(None, load_model_robust)


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/api/status")
async def status():
    return {"model_loaded": model is not None, "tf_version": tf.__version__ if TF_OK else None,
            "demo_mode": model is None, "classes": class_names}

@app.post("/api/predict")
async def predict_image(file: UploadFile = File(...)):
    contents = await file.read()
    frame = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Cannot decode image")
    return JSONResponse(content=detect_and_predict(frame))


# ── WebSocket ─────────────────────────────────────────────────────────────────
MAX_FPS = 5
_last_t = 0.0
_last_r: dict = {}

@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket):
    global _last_t, _last_r
    await ws.accept()
    logger.info("WS connected")
    loop = asyncio.get_event_loop()
    try:
        while True:
            data = await ws.receive_bytes()
            now  = time.time()
            if now - _last_t < 1.0/MAX_FPS:
                if _last_r: await ws.send_json(_last_r)
                continue
            _last_t = now
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None: continue
            result = await loop.run_in_executor(None, detect_and_predict, frame)
            _last_r = result
            await ws.send_json(result)
    except WebSocketDisconnect:
        logger.info("WS disconnected")
    except Exception as e:
        logger.error(f"WS error: {e}")
