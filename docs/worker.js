/* Runs the six models off the main thread, so the page stays smooth while they work. */
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/";
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
importScripts(PYODIDE + "pyodide.js", ORT + "ort.wasm.min.js");
ort.env.wasm.wasmPaths = ORT;
ort.env.wasm.numThreads = 1;

const THRESHOLD = 0.5;
const MODELS = [
  { id: "baseline", family: "dl", name: "Baseline CNN" },
  { id: "resnet50", family: "dl", name: "ResNet50" },
  { id: "efficientnetb0", family: "dl", name: "EfficientNetB0" },
  { id: "logreg", family: "ml", name: "Logistic Regression" },
  { id: "svm", family: "ml", name: "SVM (RBF)" },
  { id: "random_forest", family: "ml", name: "Random Forest" },
];

let pythonReady = null;
let manifest = null;
const loaded = {};   // id -> true (classical) or an ONNX session (CNN)

const progress = (text) => postMessage({ type: "progress", text });

async function startPython() {
  progress("Starting Python in your browser (first time takes a little while)…");
  const py = await loadPyodide({ indexURL: PYODIDE });
  await py.loadPackage(["numpy", "scipy", "scikit-learn", "scikit-image", "opencv-python", "pillow", "joblib"]);
  for (const file of ["ml_features.py", "engine.py"]) {
    const res = await fetch(file, { cache: "no-cache" });
    if (!res.ok) throw new Error("Could not load " + file);
    py.FS.writeFile(file, await res.text());
  }
  py.runPython("import sys; sys.path.insert(0, '.')");
  return py.pyimport("engine");
}

/* Download a model (possibly split into parts) and keep it in the browser cache for next time. */
async function download(spec) {
  const entry = manifest[spec.id];
  let cache = null;
  try { cache = await caches.open("skin-models"); } catch (_) { /* private mode: just download */ }
  const chunks = [];
  let done = 0;
  for (const part of entry.parts) {
    const url = new URL("weights/" + part, self.location).href;
    let res = cache && (await cache.match(url));
    if (!res) {
      progress("Downloading " + spec.name + " (" + Math.round(done / 1048576) + " of " +
        Math.max(1, Math.round(entry.bytes / 1048576)) + " MB, first time only)…");
      res = await fetch(url);
      if (!res.ok) throw new Error("the file " + part + " is missing from the site");
      if (cache) await cache.put(url, res.clone()).catch(() => {});
    }
    const chunk = new Uint8Array(await res.arrayBuffer());
    chunks.push(chunk);
    done += chunk.length;
  }
  const whole = new Uint8Array(done);
  let at = 0;
  for (const c of chunks) { whole.set(c, at); at += c.length; }
  return whole;
}

/* Decode JPEG and WEBP with the browser's own decoders: they give the same pixels as the desktop app,
   whereas the JPEG library inside browser-Python differs slightly and would shift the scores.
   PNG is lossless, so Python reads it directly (returns null here). */
async function decode(bytes) {
  const isJpeg = bytes[0] === 0xff && bytes[1] === 0xd8;
  const isWebp = String.fromCharCode(...bytes.subarray(8, 12)) === "WEBP";
  if (!isJpeg && !isWebp) return null;
  try {
    const blob = new Blob([isJpeg ? withoutExif(bytes) : bytes], { type: isJpeg ? "image/jpeg" : "image/webp" });
    const bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
    const { width, height } = bitmap;
    if (width * height > 50000000) return null;           // Python reports the "too large" message
    const ctx = new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently: true });
    ctx.drawImage(bitmap, 0, 0);
    bitmap.close();
    const rgba = ctx.getImageData(0, 0, width, height).data;
    const rgb = new Uint8Array(width * height * 3);
    for (let i = 0, j = 0; i < rgba.length; i += 4) { rgb[j++] = rgba[i]; rgb[j++] = rgba[i + 1]; rgb[j++] = rgba[i + 2]; }
    return { rgb, width, height };
  } catch (_) {
    return null;                                          // let Python try (and report a bad file)
  }
}

/* Drop the EXIF block, so the browser does not auto-rotate (engine.py handles rotation like app.py). */
function withoutExif(b) {
  const keep = [b.subarray(0, 2)];
  let i = 2;
  while (i + 4 <= b.length && b[i] === 0xff && b[i + 1] !== 0xda) {
    const end = i + 2 + ((b[i + 2] << 8) | b[i + 3]);
    if (b[i + 1] !== 0xe1) keep.push(b.subarray(i, end));
    i = end;
  }
  keep.push(b.subarray(i));
  return new Blob(keep);
}

/* The same input scaling each CNN was trained with. */
function cnnInput(id, px) {
  const x = new Float32Array(px.length);
  if (id === "baseline") {
    for (let i = 0; i < px.length; i++) x[i] = px[i] / 255;
  } else if (id === "resnet50") {           // Keras resnet50.preprocess_input: BGR minus ImageNet means
    for (let i = 0; i < px.length; i += 3) {
      x[i] = px[i + 2] - 103.939;
      x[i + 1] = px[i + 1] - 116.779;
      x[i + 2] = px[i] - 123.68;
    }
  } else {                                  // EfficientNet takes raw 0-255
    x.set(px);
  }
  return new ort.Tensor("float32", x, [1, 224, 224, 3]);
}

async function predict(data, family) {
  if (!manifest) {
    const res = await fetch("weights/manifest.json", { cache: "no-store" });
    if (!res.ok) throw new Error("The model files have not been added to this site yet (docs/weights/manifest.json is missing).");
    manifest = await res.json();
  }
  if (!pythonReady) pythonReady = startPython().catch((e) => { pythonReady = null; throw e; });
  const engine = await pythonReady;

  const selected = MODELS.filter((m) => family === "all" || m.family === family);
  const notes = {};
  for (const spec of selected) {
    if (loaded[spec.id]) continue;
    if (!manifest[spec.id]) { notes[spec.id] = "This model has not been added to the site."; continue; }
    try {
      const bytes = await download(spec);
      progress("Loading " + spec.name + "…");
      if (spec.family === "dl") loaded[spec.id] = await ort.InferenceSession.create(bytes);
      else { engine.load_ml(spec.id, bytes); loaded[spec.id] = true; }
    } catch (e) {
      console.warn(spec.name, e);
      notes[spec.id] = "This model could not be loaded in your browser.";
    }
  }
  if (!selected.some((m) => loaded[m.id])) throw new Error("No model could be loaded. Check your connection and try again.");

  progress("Analyzing image…");
  const mlIds = selected.filter((m) => m.family === "ml" && loaded[m.id]).map((m) => m.id);
  const img = await decode(data);
  const reply = img ? engine.analyse(data, JSON.stringify(mlIds), img.rgb, img.width, img.height)
    : engine.analyse(data, JSON.stringify(mlIds));
  const info = JSON.parse(reply.get(0));
  const pixelProxy = reply.get(1);
  const pixels = pixelProxy ? pixelProxy.toJs() : null;
  if (pixelProxy) pixelProxy.destroy();
  reply.destroy();
  if (info.error) throw new Error(info.error);

  const results = [];
  for (const spec of selected) {
    const base = { id: spec.id, family: spec.family, name: spec.name };
    let p = null, ms = 0;
    if (loaded[spec.id] && spec.family === "dl") {
      try {
        progress("Running " + spec.name + "…");
        const session = loaded[spec.id];
        const t0 = performance.now();
        const out = await session.run({ [session.inputNames[0]]: cnnInput(spec.id, pixels) });
        ms = performance.now() - t0;
        p = out[session.outputNames[0]].data[0];
      } catch (e) {
        console.warn(spec.name, e);
        notes[spec.id] = "This model ran out of memory or failed in your browser.";
      }
    } else if (loaded[spec.id] && info.ml[spec.id]) {
      p = info.ml[spec.id].p;
      ms = info.ml[spec.id].ms;
    }
    if (p === null) {
      results.push({ ...base, available: false, note: notes[spec.id] || info.ml_error });
      continue;
    }
    const isMal = p > THRESHOLD;
    results.push({ ...base, available: true, label: isMal ? "Malignant" : "Benign",
      p_malignant: p, p_benign: 1 - p, confidence: isMal ? p : 1 - p, ms });
  }
  return { results, threshold: THRESHOLD, family, lesion: info.lesion, ml_features_ms: info.ml_features_ms };
}

onmessage = async (e) => {
  try {
    const data = await predict(new Uint8Array(e.data.buffer), e.data.family);
    postMessage({ type: "done", data });
  } catch (err) {
    console.error(err);
    // Python errors are long tracebacks; show visitors only readable messages.
    const text = String((err && err.message) || "");
    postMessage({ type: "error", message: !text || text.includes("Traceback") ? "Something went wrong. Please try again." : text });
  }
};
