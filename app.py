"""Flask backend for the skin lesion classifier: six models (3 CNNs + 3 classical ML), one upload.

Run locally:    python app.py          -> http://127.0.0.1:5000
Run "properly": waitress-serve --listen=0.0.0.0:8000 app:app
"""
import base64
import io
import os
import threading
import time
import warnings

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from sklearn.ensemble import RandomForestClassifier

import ml_features as mlf

# TensorFlow is only needed for the three CNNs. If it is not installed (or broken) those three show up
# as "unavailable" and the three classical models keep working.
try:
    import tensorflow as tf
    from tensorflow.keras.applications.efficientnet import preprocess_input as effnet_preprocess
    from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
    TF_ERROR = None
except Exception as exc:  # ImportError, or a broken installation
    tf = effnet_preprocess = resnet_preprocess = None
    TF_ERROR = f"TensorFlow could not be imported ({type(exc).__name__}: {exc})"

# Folder that holds the six model files, resolved next to app.py (works from any working directory).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(BASE_DIR, "models"))
if os.path.isfile(MODEL_DIR):        # a path to one model file was given: use its folder instead
    MODEL_DIR = os.path.dirname(MODEL_DIR)
print(f"[info] Looking for models in: {MODEL_DIR}")
IMG_SIZE = (224, 224)
THRESHOLD = 0.5          # p(malignant) above this -> "Malignant" (all six models)
MAX_UPLOAD_MB = 8
MAX_PIXELS = 50_000_000  # refuse absurdly large images (decoding one could exhaust memory)

# The two model families, in display order.
FAMILIES = [
    {"id": "dl", "title": "Deep learning", "subtitle": "Convolutional neural networks on raw pixels"},
    {"id": "ml", "title": "Classical ML", "subtitle": "Scikit-learn models on 195 hand-crafted features"},
]

# Order, files and preprocessing match the notebooks. Metrics are the test-set results they printed
# (2,000 images, threshold 0.5; precision/recall/F1 = Malignant class).
MODELS = [
    # ---------------------------------------------------------------- deep learning (CNNs)
    {
        "id": "baseline", "family": "dl", "name": "Baseline CNN", "tag": "Trained from scratch",
        "file": "skin_cancer_cnn.keras", "prep": lambda x: x / 255.0,
        "summary": "A custom CNN: four convolution + pooling blocks, a 512-unit dense layer "
                   "with dropout, and a sigmoid output. Inputs are scaled to 0-1.",
        "structure": "19.3 M parameters",
        "metrics": {"accuracy": .8855, "precision": .8987, "recall": .869,
                    "specificity": .902, "f1": .8836, "auc": .9541},
    },
    {
        "id": "resnet50", "family": "dl", "name": "ResNet50", "tag": "Transfer learning",
        "file": "skin_cancer_resnet50.keras", "prep": resnet_preprocess,
        "summary": "ImageNet-pretrained ResNet50. A new head was trained first, then the last "
                   "convolutional stage was fine-tuned at a low learning rate.",
        "structure": "23.6 M parameters",
        "metrics": {"accuracy": .9290, "precision": .9395, "recall": .917,
                    "specificity": .941, "f1": .9281, "auc": .9789},
    },
    {
        "id": "efficientnetb0", "family": "dl", "name": "EfficientNetB0", "tag": "Transfer learning",
        "file": "skin_cancer_efficientnetb0.keras", "prep": effnet_preprocess,
        "summary": "ImageNet-pretrained EfficientNetB0 with the same two-phase recipe, "
                   "fine-tuned from block 6. The smallest and lightest of the three CNNs.",
        "structure": "4.1 M parameters",
        "metrics": {"accuracy": .9060, "precision": .9347, "recall": .873,
                    "specificity": .939, "f1": .9028, "auc": .9704},
    },
    # ---------------------------------------------------------------- classical machine learning
    {
        "id": "logreg", "family": "ml", "name": "Logistic Regression", "tag": "Linear baseline",
        "file": "skin_cancer_logreg.joblib",
        "summary": "A linear model on the standardised features: one weight per feature, summed into a "
                   "score. Fast and easy to interpret. Regularisation C = 10, classes balanced.",
        "structure": "195 weights + bias",
        "metrics": {"accuracy": .892, "precision": .9109, "recall": .869,
                    "specificity": .915, "f1": .8895, "auc": .9589},
    },
    {
        "id": "svm", "family": "ml", "name": "SVM (RBF)", "tag": "Kernel method",
        "file": "skin_cancer_svm.joblib",
        "summary": "A support vector machine with an RBF kernel, which can learn curved decision "
                   "boundaries. C = 4. Platt scaling turns its margin into a probability.",
        "structure": "RBF kernel, C = 4",
        "metrics": {"accuracy": .938, "precision": .9415, "recall": .934,
                    "specificity": .942, "f1": .9378, "auc": .9816},
    },
    {
        "id": "random_forest", "family": "ml", "name": "Random Forest", "tag": "Tree ensemble",
        "file": "skin_cancer_random_forest.joblib",
        "summary": "300 decision trees, each trained on a random sample of images and features, "
                   "averaged into one score. Needs no feature scaling and shows which features it used.",
        "structure": "300 trees",
        "metrics": {"accuracy": .947, "precision": .9365, "recall": .959,
                    "specificity": .935, "f1": .9476, "auc": .9856},
    },
]
METRIC_COLS = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
               ("specificity", "Specificity"), ("f1", "F1"), ("auc", "AUC")]
BEST = {k: max(MODELS, key=lambda s: s["metrics"][k])["id"] for k, _ in METRIC_COLS}

# What the classical models measure (notebook section 3): group, number of features, description.
FEATURE_GROUPS = [
    ("Colour statistics", 36, "Mean, spread, skewness and kurtosis of every channel in RGB, HSV and Lab."),
    ("Colour histograms", 48, "Distribution of RGB and HSV values (8 bins per channel)."),
    ("Lesion vs. skin colour", 12, "Colour inside the outlined lesion, outside it, and the contrast between them."),
    ("Colour variegation (C)", 8, "Share of six dermoscopic colours inside the lesion, number of colours, hue entropy."),
    ("Lesion shape & border (A, B, D)", 25, "Area, diameter, asymmetry, compactness, convexity, solidity, Hu moments, border sharpness."),
    ("Texture: GLCM", 18, "Contrast, homogeneity, energy and correlation of grey-level co-occurrences."),
    ("Texture: LBP", 28, "Histograms of local binary patterns (micro-texture)."),
    ("Texture: Gabor", 16, "Response of oriented band-pass filters."),
    ("Edges & gradients", 4, "Gradient strength, Canny edge density, Laplacian variance."),
]
assert sum(n for _, n, _ in FEATURE_GROUPS) == mlf.N_FEATURES, "feature-group table is out of date"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


# ----------------------------------------------------------------------------------------------
# Loading: every model once, at start-up. One missing or broken file does not stop the others.
# ----------------------------------------------------------------------------------------------
def load_dl(path):
    if tf is None:
        raise RuntimeError(TF_ERROR)
    net = tf.keras.models.load_model(path, compile=False)
    net(np.zeros((1, *IMG_SIZE, 3), "float32"), training=False)  # warm-up: first request is fast
    return net


def load_ml(path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        net = joblib.load(path)
    for w in caught:   # typically scikit-learn's "unpickling from another version" warning
        print(f"[warn] while loading {os.path.basename(path)}: {w.message}")

    # The feature extractor and the model must agree, otherwise predictions would be silently wrong.
    n_in = getattr(net, "n_features_in_", None)
    if n_in != mlf.N_FEATURES:
        raise ValueError(f"the model expects {n_in} features but ml_features.py produces {mlf.N_FEATURES}")
    if [int(c) for c in net.classes_] != [0, 1]:
        raise ValueError(f"unexpected class order {list(net.classes_)} (expected Benign=0, Malignant=1)")

    # The forest was saved with n_jobs=-1; for one image a thread pool only adds latency.
    clf = getattr(net, "named_steps", {}).get("clf")
    if isinstance(clf, RandomForestClassifier):
        clf.set_params(n_jobs=1)
    net.predict_proba(np.zeros((1, mlf.N_FEATURES), "float32"))  # warm-up
    return net


_nets, _errors = {}, {}
for _spec in MODELS:
    _path = os.path.join(MODEL_DIR, _spec["file"])
    try:
        _nets[_spec["id"]] = (load_dl if _spec["family"] == "dl" else load_ml)(_path)
        print(f"[ok]   {_spec['name']} loaded from {_path}")
    except Exception as exc:  # missing file, version mismatch, ...
        _errors[_spec["id"]] = f"{type(exc).__name__}: {exc}"
        print(f"[warn] {_spec['name']} NOT loaded ({_path}): {exc}")
_dl_lock = threading.Lock()  # keep concurrent requests from clashing in Keras (scikit-learn needs no lock)


# ----------------------------------------------------------------------------------------------
# Image handling
# ----------------------------------------------------------------------------------------------
class BadImage(ValueError):
    """The upload cannot be used; the message is safe to show to the visitor."""


def read_image(data):
    """Validate and decode an upload with Pillow. Returns a PIL RGB image."""
    try:
        img = Image.open(io.BytesIO(data))             # reads the header only
        if img.width * img.height > MAX_PIXELS:
            raise BadImage(f"That image is too large ({img.width} x {img.height} pixels). "
                           f"Please use one under {MAX_PIXELS // 1_000_000} megapixels.")
        return img.convert("RGB")
    except BadImage:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise BadImage("That file could not be read as an image.")


def dl_pixels(img):
    """RGB, 224x224, nearest-neighbour resize (the Keras default), raw 0-255 floats.
    Each CNN then applies its own scaling to a copy of this array."""
    return np.asarray(img.resize(IMG_SIZE, Image.NEAREST), dtype="float32")


def ml_input(data, img):
    """The classical models were trained on images read with OpenCV, so decode the upload the same way
    (falling back to the Pillow pixels for the rare file OpenCV cannot read)."""
    rgb = mlf.load_image_bytes(data)
    if rgb is None:
        rgb = mlf.rgb_from_bgr(np.ascontiguousarray(np.asarray(img)[:, :, ::-1]))
    return rgb


# ----------------------------------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------------------------------
@app.get("/")
def index():
    models = [{**s, "available": s["id"] in _nets} for s in MODELS]
    families = [{**f, "models": [m for m in models if m["family"] == f["id"]]} for f in FAMILIES]
    return render_template("index.html", max_mb=MAX_UPLOAD_MB, threshold=THRESHOLD, models=models,
                           families=families, metric_cols=METRIC_COLS, best=BEST,
                           feature_groups=FEATURE_GROUPS, n_features=mlf.N_FEATURES)


@app.get("/health")
def health():
    return jsonify(status="ok" if _nets else "no_models_loaded",
                   models={s["id"]: ("loaded" if s["id"] in _nets else _errors.get(s["id"]))
                           for s in MODELS})


@app.post("/predict")
def predict():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify(error="No image was uploaded."), 400
    family = request.form.get("family", "all")
    if family not in {"all", "ml", "dl"}:
        return jsonify(error="Choose all models, classical ML, or deep learning."), 400
    if not _nets:
        return jsonify(error="No model is loaded on the server. Check the server log."), 503

    selected_models = [s for s in MODELS if family == "all" or s["family"] == family]
    data = file.read()
    try:
        img = read_image(data)
    except BadImage as exc:
        return jsonify(error=str(exc)), 400

    have = {f["id"]: any(s["family"] == f["id"] and s["id"] in _nets for s in selected_models)
            for f in FAMILIES}
    pixels = dl_pixels(img) if have["dl"] else None

    # Classical models: segment the lesion and measure the features once, shared by all three.
    x = lesion = ml_error = None
    ml_features_ms = None
    if have["ml"]:
        try:
            t0 = time.perf_counter()
            rgb = ml_input(data, img)
            x, mask = mlf.analyse(rgb)
            x = x.reshape(1, -1)
            ml_features_ms = round((time.perf_counter() - t0) * 1000)
            jpeg = mlf.overlay_jpeg(rgb, mask)
            if jpeg:
                lesion = {"image": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"),
                          "area_pct": round(float(mask.mean()) * 100, 1)}
        except Exception as exc:  # never let one family take the other down
            app.logger.exception("Feature extraction failed")
            ml_error = f"Feature extraction failed ({type(exc).__name__})."

    results = []
    for spec in selected_models:
        base = {"id": spec["id"], "family": spec["family"], "name": spec["name"]}
        net = _nets.get(spec["id"])
        if net is None:
            results.append({**base, "available": False, "note": "This model is not loaded on the server."})
            continue
        if spec["family"] == "ml" and x is None:
            results.append({**base, "available": False, "note": ml_error})
            continue

        t0 = time.perf_counter()
        # Class order from training (both notebooks): Benign = 0, Malignant = 1
        if spec["family"] == "dl":
            batch = spec["prep"](pixels.copy())[None, ...]
            with _dl_lock:
                p_mal = float(np.asarray(net(batch, training=False))[0][0])
        else:
            p_mal = float(net.predict_proba(x)[0, 1])
        ms = round((time.perf_counter() - t0) * 1000, 1)

        is_mal = p_mal > THRESHOLD
        results.append({
            **base, "available": True,
            "label": "Malignant" if is_mal else "Benign",
            "p_malignant": p_mal, "p_benign": 1.0 - p_mal,
            "confidence": p_mal if is_mal else 1.0 - p_mal, "ms": ms,
        })
    return jsonify(results=results, threshold=THRESHOLD, family=family,
                   lesion=lesion, ml_features_ms=ml_features_ms)


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error=f"Image is too large. The limit is {MAX_UPLOAD_MB} MB."), 413


if __name__ == "__main__":
    # debug=False on purpose: the debug reloader would load TensorFlow (and all the models) twice.
    app.run(host="127.0.0.1", port=5000, debug=False)
