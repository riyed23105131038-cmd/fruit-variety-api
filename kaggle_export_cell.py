# ===================================================================
# Kaggle notebook-এর একদম শেষে নতুন একটা Code cell বানিয়ে এটা paste করে Run দাও
# কাজ: (১) সেরা মডেলকে TFLite-এ convert
#      (২) "এটা আমাদের ফল না" (Out-of-Distribution) ধরার জন্য feature centroid + threshold বানানো
# ===================================================================
import json, os, glob, random
import numpy as np
import tensorflow as tf
from tensorflow import keras

BEST = "Proposed_CNN"   # চাইলে "MobileNetV2_TL" বা "Paper_CNN" দিতে পারো
OOD_PERCENTILE = 99     # validation ছবির ৯৯%-কে "চেনা" ধরে threshold ঠিক করা

try:
    m = MODELS[BEST]
except NameError:
    m = keras.models.load_model(f"outputs/{BEST}.keras")

# শেষ GlobalAveragePooling layer = ছবির "feature vector" (Proposed CNN-এ 256টা সংখ্যা)
gap = [l for l in m.layers if isinstance(l, keras.layers.GlobalAveragePooling2D)][-1]
two_head = keras.Model(m.inputs, [m.outputs[0], gap.output])

def feats_of(ds):
    P, F, Y = [], [], []
    for x, y in ds:
        p, f = two_head(x, training=False)
        P.append(p.numpy()); F.append(f.numpy()); Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(F), np.concatenate(Y)

def l2n(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)

# ---- (ক) প্রতিটা variety-র গড় feature (centroid), training ছবি থেকে ----
_, F_tr, Y_tr = feats_of(train_ds)
F_tr = l2n(F_tr)
centroids = l2n(np.stack([F_tr[Y_tr == k].mean(0) for k in range(NUM_CLASSES)]))

def ood_score(F):
    """সবচেয়ে কাছের centroid থেকে cosine distance — বড় মানে অচেনা ছবি"""
    return 1 - (l2n(F) @ centroids.T).max(1)

# ---- (খ) Validation ছবি থেকে threshold ----
_, F_val, _ = feats_of(val_ds)
s_val = ood_score(F_val)
THR = float(np.percentile(s_val, OOD_PERCENTILE))

# ---- (গ) যাচাই: চেনা ছবি কত % গ্রহণ, অচেনা ছবি কত % বাতিল ----
P_te, F_te, _ = feats_of(test_ds)
acc_in = (ood_score(F_te) <= THR).mean() * 100

def load_imgs(paths):
    return np.stack([np.asarray(keras.utils.load_img(p, target_size=(100, 100)), dtype="float32") for p in paths])

ood_sets = {}
rng = np.random.default_rng(0)
ood_sets["Random noise"] = rng.uniform(0, 255, (200, 100, 100, 3)).astype("float32")
ood_sets["Solid colours"] = np.repeat(np.repeat(rng.uniform(0, 255, (200, 1, 1, 3)), 100, 1), 100, 2).astype("float32")
root = globals().get("src_root")              # Kaggle-এ Section 3 থেকে আসে
if root and os.path.isdir(os.path.join(root, "Test")):
    others = [d for d in sorted(os.listdir(os.path.join(root, "Test")))
              if d.split()[0] not in ("Apple", "Pear", "Grape")]
    random.Random(0).shuffle(others)
    paths = [p for d in others[:15] for p in sorted(glob.glob(os.path.join(root, "Test", d, "*")))[:40]]
    if paths:
        ood_sets[f"Other Fruits-360 classes ({min(15, len(others))} types)"] = load_imgs(paths)

print(f"Threshold (cosine distance) = {THR:.4f}")
print(f"✅ চেনা test ছবি গ্রহণ (in-distribution accepted): {acc_in:.1f}%")
for name, X in ood_sets.items():
    _, F_o = two_head.predict(X, batch_size=50, verbose=0)
    print(f"🚫 {name}: বাতিল (rejected) {(ood_score(F_o) > THR).mean() * 100:.1f}%")

# ---- (ঘ) TFLite export: দুইটা output (probabilities + features) ----
@tf.function(input_signature=[tf.TensorSpec([1, 100, 100, 3], tf.float32)])
def serve(x):
    p, f = two_head(x, training=False)
    return {"probs": p, "features": f}

converter = tf.lite.TFLiteConverter.from_concrete_functions([serve.get_concrete_function()], two_head)
tflite_model = converter.convert()

os.makedirs("deploy", exist_ok=True)
with open("deploy/fruit_model.tflite", "wb") as f:
    f.write(tflite_model)

try:
    acc = next(r["Test acc (%)"] for r in RESULTS if r["Model"] == BEST)
except NameError:
    acc = None
with open("deploy/labels.json", "w") as f:
    json.dump({"model_name": BEST, "test_accuracy": acc, "image_size": [100, 100], "classes": CLASSES,
               "ood": {"threshold": THR, "percentile": OOD_PERCENTILE,
                       "centroids": np.round(centroids, 6).tolist()}}, f)

# ---- (ঙ) TFLite আর Keras একই উত্তর দিচ্ছে কিনা ----
it = tf.lite.Interpreter(model_content=tflite_model); it.allocate_tensors()
inp = it.get_input_details()[0]
outs = {o["shape"][-1]: o["index"] for o in it.get_output_details()}
xb = np.concatenate([x.numpy() for x, _ in test_ds.take(2)]).astype("float32")[:50]
lite = []
for img in xb:
    it.set_tensor(inp["index"], img[None]); it.invoke()
    lite.append(it.get_tensor(outs[NUM_CLASSES])[0].argmax())
match = (np.array(lite) == P_te[:50].argmax(1)).mean() * 100

print(f"\n✅ deploy/fruit_model.tflite — {len(tflite_model)/1e6:.2f} MB | deploy/labels.json — {len(CLASSES)} ক্লাস")
print(f"🔎 Keras বনাম TFLite prediction মিল: {match:.1f}% (100% হওয়া উচিত)")
print("👉 ডান পাশে Output → /kaggle/working/deploy থেকে দুইটা ফাইল ডাউনলোড করো")
