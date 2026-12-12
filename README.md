# Skin Lesion Classifier: six-model web app

One upload, six models. The page runs three **deep-learning CNNs** (Baseline CNN, ResNet50, EfficientNetB0)
and three **classical machine-learning models** (Logistic Regression, SVM, Random Forest) on the same
image and shows each model's verdict and score, a verdict for each family, and whether everything agrees.

- The **CNNs** get the pixel scaling they were trained with (÷255, ResNet `preprocess_input`, raw 0-255).
- The **classical models** get 195 hand-crafted features (colour, lesion shape and border, texture, edges),
  computed by `ml_features.py`, which is copied from the training notebook so the numbers are identical.
  The lesion outline the features were measured on is shown in the results so you can see when the
  automatic segmentation went wrong.

```
skin-cancer-web/
├── app.py                  Flask backend (loads all 6 models, /predict API)
├── ml_features.py          the notebook's feature extraction (195 features) + upload decoding
├── requirements.txt
├── models/                 <- YOU add the six model files here
│   ├── skin_cancer_cnn.keras
│   ├── skin_cancer_resnet50.keras
│   ├── skin_cancer_efficientnetb0.keras
│   ├── skin_cancer_logreg.joblib
│   ├── skin_cancer_svm.joblib
│   └── skin_cancer_random_forest.joblib
├── templates/index.html
└── static/ (style.css, script.js)
```

## Run it

1. Download the six files from `MyDrive/skin_cancer_models/` into `models/` (names must match exactly).
2. Terminal in this folder:

   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1        # Windows PowerShell  (Mac/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   python app.py
   ```
3. Open http://127.0.0.1:5000. Start-up takes a while because the three CNNs load and warm up.
   The terminal prints `[ok]` or `[warn]` per model. A model that cannot be loaded is greyed out on the page
   and the others still work. `http://127.0.0.1:5000/health` shows each model's status and the reason.

For other devices or hosting: `waitress-serve --listen=0.0.0.0:8000 app:app`.

## Check that it matches your notebook

The last cell of the classical notebook printed these predictions. Upload the same two test images
(`test/Benign/6299.jpg` and `test/Malignant/5602.jpg` from the dataset) and the three classical rows should
show the same scores (to about the second decimal; tiny differences can come from library versions):

| Image | Logistic Regression | SVM (RBF) | Random Forest |
|---|---|---|---|
| `6299.jpg` (Benign) | 8.4% | 6.9% | 25.3% |
| `5602.jpg` (Malignant) | 96.7% | 98.9% | 75.7% |

If these are far off, check the scikit-learn version first (next section).

## Versions that matter

* **scikit-learn must be 1.6.1.** The `.joblib` files are pickled scikit-learn objects, which are only
  guaranteed to load with the version that saved them. `requirements.txt` pins it. If you ever see an
  `InconsistentVersionWarning` in the terminal, the version differs: either install 1.6.1 or re-save the
  models from Colab with the version you have locally.
* If a `.joblib` file fails to load with `No module named 'numpy._core'`, it was saved with numpy 2.x and
  your local numpy is older: `pip install -U numpy`.
* The app refuses a classical model whose number of input features is not 195, so a wrong file is reported
  at start-up instead of silently giving wrong answers.
* **TensorFlow is optional.** If it is not installed, the three CNNs show as unavailable and the classical
  models still work. That makes a light ML-only deployment possible: delete the `tensorflow-cpu` line from
  `requirements.txt` and leave the `.keras` files out.

## Size, memory and speed

| | Files | Notes |
|---|---|---|
| CNNs | 231 + 215 + 42 MB | Include optimizer state; see the shrink snippet below |
| Classical models | about 14 MB in total | Logistic Regression is tiny, SVM 3 MB, Random Forest 11 MB |

Shrink the CNN files (in Colab, before downloading) to about 190 MB total with no change in predictions:

```python
for f in ["skin_cancer_cnn", "skin_cancer_resnet50", "skin_cancer_efficientnetb0"]:
    m = tf.keras.models.load_model(f"/content/drive/MyDrive/skin_cancer_models/{f}.keras", compile=False)
    m.save(f"/content/{f}.keras")      # saved without optimizer state
```

All six stay in memory: plan for roughly 1.5-2 GB RAM with the CNNs (the classical models add very little).
The classical side is fast: in testing, measuring the 195 features took about 0.05-0.15 s per image on a
2-core CPU (done once and shared by the three classical models), and the three classifiers together added
only a few milliseconds. The CNNs take as long as they did before.

## Settings (top of `app.py`)

| Setting | Default | Meaning |
|---|---|---|
| `MODEL_DIR` | `models` | Folder with the model files (or set the `MODEL_DIR` environment variable) |
| `THRESHOLD` | `0.5` | p(malignant) above this is shown as "Malignant" (applies to all six models) |
| `MAX_UPLOAD_MB` | `8` | Largest accepted file |
| `MAX_PIXELS` | `50,000,000` | Largest accepted image size in pixels (protects memory) |

The metrics tables and model cards on the page come from the `MODELS` list in `app.py`. If you retrain,
update the numbers there. The feature-group table comes from `FEATURE_GROUPS`; the app checks at start-up
that it adds up to the number of features `ml_features.py` produces.

## API

`POST /predict` with a multipart form field `image` and optional `family` (`all`, `ml`, or `dl`; defaults to
`all`) returns predictions only for the selected family:

```json
{
  "results": [{"id": "random_forest", "family": "ml", "name": "Random Forest", "available": true,
               "label": "Malignant", "p_malignant": 0.757, "p_benign": 0.243, "confidence": 0.757, "ms": 11.2}, "..."],
  "threshold": 0.5,
  "lesion": {"image": "data:image/jpeg;base64,...", "area_pct": 12.4},
  "ml_features_ms": 83
}
```

`family` is `dl` or `ml`. A model that is not loaded (or a family whose feature extraction failed) comes back
with `"available": false` and a `note`.

## If you change the feature extraction

Do not edit `ml_features.py` casually. Every function in it must stay the same as in the notebook, because the
saved models were trained on exactly those numbers. If you retrain with different features, replace the file
with the new notebook's functions, update `FEATURE_GROUPS`, and save new `.joblib` files.

Not a medical device. Do not use it for diagnosis or treatment decisions.
