"""
Fruit Variety Classifier — FastAPI backend
-----------------------------------------
- GET  /          → ওয়েবসাইট (ছবি upload করার UI)
- POST /predict   → ছবি নিয়ে variety prediction (top-3) ফেরত দেয়
- GET  /health    → Render-এর health check
- GET  /info      → মডেল ও ক্লাসের তথ্য

Out-of-distribution ("এটা আমাদের ফল না") ধরা: ছবির feature vector-কে প্রতিটা variety-র
গড় feature (centroid)-এর সাথে তুলনা করা হয়। সবচেয়ে কাছের centroid-ও যদি threshold-এর চেয়ে
দূরে থাকে, তাহলে ছবিটা অচেনা ধরা হয়।

মডেলটা TFLite ফরম্যাটে, LiteRT runtime দিয়ে চলে — পুরো TensorFlow লাগে না,
তাই Render-এর free plan-এর 512 MB RAM-এ আরামে চলে।
"""
import io
import json
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from ai_edge_litert.interpreter import Interpreter

BASE = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE / "model" / "fruit_model.tflite"
LABELS_PATH = BASE / "model" / "labels.json"
STATIC = BASE / "app" / "static"
MAX_BYTES = 8 * 1024 * 1024  # 8 MB
# ছবির চারপাশের ৬ pixel-এর কত অংশ সাদা/হালকা হতে হবে (Fruits-360-এর সব ছবিতে ≥ 0.54)
BG_MIN_WHITE = 0.30

# ---- মডেল একবারই লোড হয় (server চালু হওয়ার সময়) ----
meta = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
CLASSES = meta["classes"]
IMG_SIZE = tuple(meta.get("image_size", [100, 100]))

interpreter = Interpreter(model_path=str(MODEL_PATH), num_threads=1)
interpreter.allocate_tensors()
INP = interpreter.get_input_details()[0]
# output দুইটা: probabilities (২৬টা) আর feature vector — shape দেখে চেনা হয়
_outs = {o["shape"][-1]: o["index"] for o in interpreter.get_output_details()}
PROB_IDX = _outs[len(CLASSES)]
FEAT_IDX = next((i for n, i in _outs.items() if n != len(CLASSES)), None)

# ---- "চেনা ফল কিনা" (Out-of-Distribution) যাচাইয়ের তথ্য ----
OOD = meta.get("ood")
CENTROIDS = np.asarray(OOD["centroids"], dtype=np.float32) if OOD and FEAT_IDX is not None else None
OOD_THR = float(OOD["threshold"]) if CENTROIDS is not None else None

app = FastAPI(title="Fruit Variety Classifier", version="1.0")
# অন্য সাইট (যেমন portfolio) থেকে API কল করতে দেওয়ার জন্য
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def border_white_ratio(img: Image.Image) -> float:
    """আসল ছবির (padding ছাড়া) চারপাশের ৬ pixel-এর কত অংশ প্রায়-সাদা।
    Fruits-360-এ ফল সবসময় সাদা background-এ; মানুষ/ঘর/রাস্তার ছবিতে কিনারা প্রায় কখনো সাদা না।"""
    a = np.asarray(img.convert("RGB").resize((100, 100)), dtype=np.int16)
    ring = np.ones((100, 100), bool)
    ring[6:-6, 6:-6] = False
    px = a[ring]
    whiteish = (px.min(axis=1) > 200) & ((px.max(axis=1) - px.min(axis=1)) < 40)
    return float(whiteish.mean())


def preprocess(raw: bytes):
    """ছবিকে training-এর মতো বানানো: RGB, সাদা background দিয়ে square, 100x100, 0–255 float.
    সাথে background-এর সাদা অংশের অনুপাতও ফেরত দেয়।"""
    img = Image.open(io.BytesIO(raw))
    img = ImageOps.exif_transpose(img)          # মোবাইলের ছবি ঘুরে থাকলে ঠিক করা
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    img = img.convert("RGB")
    bg_white = border_white_ratio(img)
    side = max(img.size)                         # Fruits-360-এর মতো সাদা square canvas-এ মাঝখানে বসানো
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    canvas = canvas.resize(IMG_SIZE, Image.BILINEAR)
    return np.asarray(canvas, dtype=np.float32)[None, ...], bg_white   # (1,100,100,3); Rescaling মডেলের ভেতরেই


def pretty(name: str) -> str:
    return name[:-2] if name.endswith(" 1") else name


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {"model": meta.get("model_name", "Proposed_CNN"), "test_accuracy": meta.get("test_accuracy"),
            "unknown_detection": CENTROIDS is not None,
            "num_classes": len(CLASSES), "classes": [pretty(c) for c in CLASSES], "image_size": IMG_SIZE}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "খালি ফাইল")
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "ছবি 8 MB-এর বেশি বড়")
    try:
        x, bg_white = preprocess(raw)
    except Exception:
        raise HTTPException(400, "এটা ছবি ফাইল না, বা পড়া যাচ্ছে না")

    t0 = time.perf_counter()
    interpreter.set_tensor(INP["index"], x.astype(INP["dtype"]))
    interpreter.invoke()
    probs = interpreter.get_tensor(PROB_IDX)[0].astype(float)

    # পরীক্ষা ১: ছবির feature সবচেয়ে কাছের variety-centroid থেকে কত দূরে (cosine distance)
    ood_score, reason = None, None
    if CENTROIDS is not None:
        f = interpreter.get_tensor(FEAT_IDX)[0].astype(np.float32)
        f = f / (np.linalg.norm(f) + 1e-8)
        ood_score = float(1 - (CENTROIDS @ f).max())
        if ood_score > OOD_THR:
            reason = "unknown"
    # পরীক্ষা ২: background — মানুষ, ঘর, রাস্তা ইত্যাদির ছবিতে চারপাশ সাদা থাকে না
    if bg_white < BG_MIN_WHITE:
        reason = reason or "background"
    supported = reason is None
    messages = {
        "unknown": "This doesn't look like one of the 26 supported apple / pear / grape varieties.",
        "background": "This doesn't look like a single fruit on a plain white background "
                      "(people, rooms, outdoor scenes and busy backgrounds are not supported).",
    }
    ms = (time.perf_counter() - t0) * 1000

    top = np.argsort(probs)[::-1][:3]
    best = int(top[0])
    return {
        "supported": supported,
        "reason": reason,
        "message": messages.get(reason),
        "background_white": round(bg_white, 3),
        "ood_score": None if ood_score is None else round(ood_score, 4),
        "ood_threshold": None if OOD_THR is None else round(OOD_THR, 4),
        "prediction": pretty(CLASSES[best]),
        "fruit": CLASSES[best].split()[0],
        "confidence": round(float(probs[best]), 4),
        "top3": [{"label": pretty(CLASSES[i]), "confidence": round(float(probs[i]), 4)} for i in top],
        "inference_ms": round(ms, 2),
    }


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")
