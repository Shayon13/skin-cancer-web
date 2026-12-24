import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "models"
OUT = ROOT / "docs" / "weights"
PART = 20 * 1024 * 1024          # GitHub's web upload accepts files up to 25 MB

CNNS = {"baseline": "skin_cancer_cnn", "resnet50": "skin_cancer_resnet50",
        "efficientnetb0": "skin_cancer_efficientnetb0"}
CLASSICAL = {"logreg": "skin_cancer_logreg", "svm": "skin_cancer_svm",
             "random_forest": "skin_cancer_random_forest"}


def convert(path):
    """Keras -> ONNX (bytes), then check both give the same answers.
    Keras runs on its PyTorch backend here: it needs far less memory to export than TensorFlow."""
    os.environ["KERAS_BACKEND"] = "torch"      # must be set before keras is imported
    import keras
    import numpy as np
    import onnxruntime as ort
    import torch

    model = keras.saving.load_model(path, compile=False)
    buffer = io.BytesIO()
    torch.onnx.export(model, (torch.zeros(1, 224, 224, 3),), buffer, input_names=["image"],
                      output_names=["score"], opset_version=17, dynamo=False)
    data = buffer.getvalue()

    session = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(3):
        x = rng.uniform(0, 1 if "cnn" in path.name else 255, (1, 224, 224, 3)).astype("float32")
        with torch.no_grad():
            a = float(model(x, training=False)[0][0])
        b = float(session.run(None, {"image": x})[0][0][0])
        worst = max(worst, abs(a - b))
    if worst > 1e-3:
        raise RuntimeError(f"converted model differs from the original by {worst}")
    print(f"       checked: largest difference from the Keras model = {worst:.2e}")
    return data


def convert_in_new_process(path):
    """Convert one CNN in its own process, so its memory is freed before the next one."""
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "model.onnx"
        env = {**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3"}
        done = subprocess.run([sys.executable, __file__, "--convert", str(path), str(target)], env=env)
        if done.returncode != 0:
            raise RuntimeError("conversion failed, see the messages above")
        return target.read_bytes()


def write_parts(model_id, data):
    tag = hashlib.sha256(data).hexdigest()[:8]     # new name when the model changes (beats browser caches)
    names = []
    for i in range(0, len(data), PART):
        name = f"{model_id}-{tag}-{i // PART}.bin"
        (OUT / name).write_bytes(data[i:i + PART])
        names.append(name)
    return {"parts": names, "bytes": len(data)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.bin"):
        old.unlink()
    manifest, failed = {}, []
    for model_id, stem in {**CNNS, **CLASSICAL}.items():
        path = SRC / (stem + (".keras" if model_id in CNNS else ".joblib"))
        if not path.is_file():
            print(f"[skip] {path.name} not found")
            failed.append(path.name)
            continue
        try:
            print(f"[..]   {path.name}")
            data = convert_in_new_process(path) if model_id in CNNS else path.read_bytes()
            manifest[model_id] = write_parts(model_id, data)
            print(f"[ok]   {path.name}: {len(data) / 1e6:.1f} MB, {len(manifest[model_id]['parts'])} part(s)")
        except Exception as exc:
            print(f"[FAIL] {path.name}: {type(exc).__name__}: {exc}")
            failed.append(path.name)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"\n{len(manifest)} of 6 models are ready in {OUT}")
    if failed:
        print("Not included:", ", ".join(failed))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--convert"]:
        Path(sys.argv[3]).write_bytes(convert(Path(sys.argv[2])))
    else:
        main()
