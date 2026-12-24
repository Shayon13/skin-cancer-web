"""Browser version of the prediction code in app.py (runs inside the page with Pyodide)."""
import base64
import io
import json
import time

import joblib
import numpy as np
from PIL import Image, UnidentifiedImageError
from sklearn.ensemble import RandomForestClassifier

import ml_features as mlf

IMG_SIZE = (224, 224)
MAX_PIXELS = 50_000_000
_ml = {}


def load_ml(model_id, data):
    net = joblib.load(io.BytesIO(bytes(data.to_py())))
    n_in = getattr(net, "n_features_in_", None)
    if n_in != mlf.N_FEATURES:
        raise ValueError(f"the model expects {n_in} features but ml_features.py produces {mlf.N_FEATURES}")
    if [int(c) for c in net.classes_] != [0, 1]:
        raise ValueError(f"unexpected class order {list(net.classes_)} (expected Benign=0, Malignant=1)")
    clf = getattr(net, "named_steps", {}).get("clf")
    if isinstance(clf, RandomForestClassifier):
        clf.set_params(n_jobs=1)
    net.predict_proba(np.zeros((1, mlf.N_FEATURES), "float32"))
    _ml[model_id] = net


# EXIF orientation -> the transform cv2.imdecode applies (app.py's classical models see the rotated photo)
ROTATIONS = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
             4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
             6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE, 8: Image.Transpose.ROTATE_90}


def analyse(data, ml_ids_json, decoded=None, width=0, height=0):
    """Check the upload, return the CNN pixels and the classical models' scores."""
    data = bytes(data.to_py())
    try:
        img = Image.open(io.BytesIO(data))
        if img.width * img.height > MAX_PIXELS:
            return json.dumps({"error": f"That image is too large ({img.width} x {img.height} pixels). "
                                        f"Please use one under {MAX_PIXELS // 1_000_000} megapixels."}), None
        orientation = img.getexif().get(274) if img.format == "JPEG" else None
        if decoded is None:
            img = img.convert("RGB")
        else:
            img = Image.fromarray(np.asarray(decoded.to_py(), dtype="uint8").reshape(height, width, 3))
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return json.dumps({"error": "That file could not be read as an image."}), None

    pixels = np.asarray(img.resize(IMG_SIZE, Image.NEAREST), dtype="uint8").tobytes()
    out = {"ml": {}, "lesion": None, "ml_features_ms": None, "ml_error": None}
    ml_ids = json.loads(ml_ids_json)
    if not ml_ids:
        return json.dumps(out), pixels

    try:
        t0 = time.perf_counter()
        if decoded is None:
            rgb = mlf.load_image_bytes(data)
            if rgb is None:
                rgb = mlf.rgb_from_bgr(np.ascontiguousarray(np.asarray(img)[:, :, ::-1]))
        else:
            upright = img.transpose(ROTATIONS[orientation]) if orientation in ROTATIONS else img
            rgb = mlf.rgb_from_bgr(np.ascontiguousarray(np.asarray(upright)[:, :, ::-1]))
        x, mask = mlf.analyse(rgb)
        x = x.reshape(1, -1)
        out["ml_features_ms"] = round((time.perf_counter() - t0) * 1000)
        jpeg = mlf.overlay_jpeg(rgb, mask)
        if jpeg:
            out["lesion"] = {"image": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"),
                             "area_pct": round(float(mask.mean()) * 100, 1)}
    except Exception as exc:
        out["ml_error"] = f"Feature extraction failed ({type(exc).__name__})."
        return json.dumps(out), pixels

    for model_id in ml_ids:
        t0 = time.perf_counter()
        p = float(_ml[model_id].predict_proba(x)[0, 1])
        out["ml"][model_id] = {"p": p, "ms": round((time.perf_counter() - t0) * 1000, 1)}
    return json.dumps(out), pixels
