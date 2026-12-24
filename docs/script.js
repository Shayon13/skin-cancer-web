(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const root = document.documentElement;
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const darkQuery = window.matchMedia("(prefers-color-scheme: dark)");

  /* =====================================================================
     Theme toggle (saved in this browser; follows the system until chosen)
     ===================================================================== */
  const themeBtn = $("themeBtn");
  const effectiveTheme = () => root.dataset.theme || (darkQuery.matches ? "dark" : "light");

  function syncThemeButton() {
    const next = effectiveTheme() === "dark" ? "light" : "dark";
    themeBtn.setAttribute("aria-label", "Switch to " + next + " theme");
  }

  themeBtn.addEventListener("click", () => {
    const next = effectiveTheme() === "dark" ? "light" : "dark";
    root.classList.add("theme-transition");
    root.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch (_) { /* storage blocked: still works for this visit */ }
    syncThemeButton();
    setTimeout(() => root.classList.remove("theme-transition"), 350);
  });
  if (darkQuery.addEventListener) darkQuery.addEventListener("change", syncThemeButton);
  syncThemeButton();

  /* =====================================================================
     Header: mobile menu, scrolled state, current-section highlight
     ===================================================================== */
  const header = $("siteHeader");
  const nav = $("nav");
  const menuBtn = $("menuBtn");

  function setMenu(open) {
    nav.classList.toggle("is-open", open);
    menuBtn.setAttribute("aria-expanded", String(open));
    menuBtn.setAttribute("aria-label", open ? "Close menu" : "Open menu");
  }
  const menuIsOpen = () => menuBtn.getAttribute("aria-expanded") === "true";

  menuBtn.addEventListener("click", () => setMenu(!menuIsOpen()));
  nav.addEventListener("click", (e) => { if (e.target.closest("a")) setMenu(false); });
  document.addEventListener("click", (e) => { if (menuIsOpen() && !header.contains(e.target)) setMenu(false); });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && menuIsOpen()) { setMenu(false); menuBtn.focus(); }
  });
  const wideQuery = window.matchMedia("(min-width: 720px)");
  if (wideQuery.addEventListener) wideQuery.addEventListener("change", (e) => { if (e.matches) setMenu(false); });

  let scrollTicking = false;
  function onScroll() {
    if (scrollTicking) return;
    scrollTicking = true;
    requestAnimationFrame(() => {
      header.classList.toggle("is-scrolled", window.scrollY > 8);
      scrollTicking = false;
    });
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  const navLinks = Array.from(nav.querySelectorAll('a[href^="#"]'));
  if ("IntersectionObserver" in window) {
    const clearCurrent = () => navLinks.forEach((a) => a.removeAttribute("aria-current"));
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          clearCurrent();
          const link = navLinks.find((a) => a.getAttribute("href") === "#" + entry.target.id);
          if (link) link.setAttribute("aria-current", "true");
        });
      },
      { rootMargin: "-40% 0px -55% 0px" }
    );
    ["top", ...navLinks.map((a) => a.getAttribute("href").slice(1))].forEach((id) => {
      const el = $(id);
      if (el) io.observe(el);
    });
  }

  /* =====================================================================
     Analyzer
     ===================================================================== */
  const section = $("analyze");
  const MAX_MB = Number(section.dataset.maxMb) || 8;
  const MAX_BYTES = MAX_MB * 1024 * 1024;
  const parsedThreshold = Number(section.dataset.threshold);
  const THRESHOLD = parsedThreshold > 0 && parsedThreshold < 1 ? parsedThreshold : 0.5;
  const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];

  const form = $("form");
  const input = $("file");
  const camera = $("camera");
  const cameraBtn = $("cameraBtn");
  const dropzone = $("dropzone");
  const previewImg = $("previewImg");
  const fileRow = $("fileRow");
  const fileName = $("fileName");
  const fileInfo = $("fileInfo");
  const analyzeBtn = $("analyzeBtn");
  const clearBtn = $("clearBtn");
  const modelChoices = Array.from(document.querySelectorAll(".model-choice"));
  const loadingMessage = $("loadingMessage");

  const resultCard = $("resultCard");
  const placeholder = $("placeholder");
  const loading = $("loading");
  const errorBox = $("error");
  const output = $("output");
  const srStatus = $("srStatus");
  const badge1 = $("badge1");
  const badge2 = $("badge2");

  const rowTpl = $("rowTpl");
  const groupEls = Array.from(document.querySelectorAll("#groups .mgroup"));
  const lesionFig = document.querySelector('#groups [data-role="lesion"]');

  let currentFile = null;
  let previewUrl = null;
  let animToken = 0;
  let selectedFamily = "all";

  modelChoices.forEach((button) => {
    button.addEventListener("click", () => {
      selectedFamily = button.dataset.family;
      modelChoices.forEach((choice) => {
        const selected = choice === button;
        choice.classList.toggle("is-selected", selected);
        choice.setAttribute("aria-pressed", String(selected));
      });
    });
  });

  const pct = (x) => (x * 100).toFixed(1) + "%";
  const clamp01 = (x) => Math.min(1, Math.max(0, Number(x) || 0));
  const fmtSize = (bytes) =>
    bytes >= 1048576 ? (bytes / 1048576).toFixed(1) + " MB" : Math.max(1, Math.round(bytes / 1024)) + " KB";

  /* ---------- Result panel states ---------- */
  function showOnly(which) {
    placeholder.hidden = which !== "placeholder";
    loading.hidden = which !== "loading";
    errorBox.hidden = which !== "error";
    output.hidden = which !== "output";
    modelChoices.forEach((button) => { button.disabled = which === "loading"; });
    if (which === "loading") {
      loadingMessage.textContent = selectedFamily === "all" ? "Running all models…" :
        "Running " + (selectedFamily === "ml" ? "classical ML" : "deep-learning") + " models…";
    }

    resultCard.dataset.state = which === "placeholder" ? "idle" : which;
    dropzone.classList.toggle("is-scanning", which === "loading");
    badge2.classList.toggle("is-done", which === "output");
    if (which === "loading") srStatus.textContent = "Analyzing image";
  }

  function showError(message) {
    errorBox.textContent = message;
    srStatus.textContent = "";
    showOnly("error");
  }

  /* On stacked (phone/tablet) layouts the result sits below the upload card: bring it into view */
  const stackedQuery = window.matchMedia("(max-width: 899px)");
  function revealResult() {
    if (!stackedQuery.matches) return;
    resultCard.scrollIntoView({ behavior: reduceMotion.matches ? "auto" : "smooth", block: "nearest" });
  }

  const fmtMs = (ms) => (ms < 10 ? Number(ms).toFixed(1) : String(Math.round(ms))) + " ms";

  /* Verdict for a set of available results: all malignant, all benign, or mixed */
  function tally(live) {
    const nMal = live.filter((r) => r.label === "Malignant").length;
    const state = !live.length ? "na" : nMal === live.length ? "malignant" : nMal === 0 ? "benign" : "mixed";
    return { n: live.length, nMal, state };
  }

  /* One family of models (deep learning / classical ML): header chip + one row per model */
  function renderGroup(el, rows, thrPct) {
    const list = el.querySelector('[data-role="list"]');
    const chip = el.querySelector('[data-role="summary"]');
    const dots = [];
    list.replaceChildren();
    el.hidden = rows.length === 0;
    if (!rows.length) return dots;

    const t = tally(rows.filter((r) => r.available));
    chip.dataset.verdict = t.state;
    chip.textContent =
      t.state === "na" ? "Unavailable"
      : t.state === "mixed" ? t.nMal + " of " + t.n + " Malignant"
      : (t.n > 1 ? "All agree · " : "") + (t.state === "malignant" ? "Malignant" : "Benign");

    list.style.setProperty("--thr", thrPct + "%");
    rows.forEach((r) => {
      const li = rowTpl.content.firstElementChild.cloneNode(true);
      li.querySelector(".mrow-name").textContent = r.name;
      if (r.available) {
        const pMal = clamp01(r.p_malignant);
        li.dataset.verdict = r.label.toLowerCase();
        li.querySelector(".chip").textContent = r.label;
        li.querySelector(".mrow-score").textContent = "Malignant score " + pct(pMal);
        li.querySelector(".mrow-ms").textContent = fmtMs(r.ms);
        li.querySelector(".mm").setAttribute("role", "img");
        li.querySelector(".mm").setAttribute("aria-label", r.name + ": malignant score " + pct(pMal) + ", threshold " + thrPct + "%");
        dots.push([li.querySelector(".mm-dot"), pMal]);
      } else {
        li.dataset.verdict = "na";
        li.querySelector(".chip").textContent = "Unavailable";
        li.querySelector(".mrow-score").textContent = r.note || "This model is not available.";
      }
      list.appendChild(li);
    });
    return dots;
  }

  function renderResult(data) {
    const rows = data.results || [];
    const live = rows.filter((r) => r.available);
    if (!live.length) {
      showError("None of the models could score this image. Please try a different one.");
      return;
    }
    const all = tally(live);
    const thrPct = Math.round(THRESHOLD * 1000) / 10;
    const missing = rows.length - live.length;

    $("verdictText").textContent = all.state === "mixed" ? "Models disagree" : live[0].label;
    $("confidence").textContent =
      (all.state === "mixed" ? all.nMal + " of " + all.n + " selected models predict Malignant"
        : all.n > 1 ? "All " + all.n + " available selected models agree"
        : "Based on the one model that is available") +
      (missing ? " · " + missing + " not available" : "");

    const dots = [];
    groupEls.forEach((el) => {
      const family = el.dataset.family;
      dots.push(...renderGroup(el, rows.filter((r) => r.family === family), thrPct));
      const meta = el.querySelector('[data-role="meta"]');
      if (meta) {
        const show = family === "ml" && data.ml_features_ms != null && !el.hidden;
        meta.hidden = !show;
        if (show) meta.textContent = "Features measured in " + fmtMs(data.ml_features_ms) + ", shared by all the classical models. The times above are the classifiers alone.";
      }
    });

    if (lesionFig) {
      const ok = data.lesion && data.lesion.image;
      lesionFig.hidden = !ok;
      if (ok) {
        lesionFig.querySelector('[data-role="lesion-img"]').src = data.lesion.image;
        lesionFig.querySelector('[data-role="lesion-text"]').textContent =
          "It covers " + data.lesion.area_pct + "% of the image. If the outline misses the lesion, treat the classical scores with extra caution.";
      }
    }

    srStatus.textContent =
      (all.state === "mixed" ? "Selected models disagree. " : "Selected models predict " + live[0].label + ". ") +
      live.map((r) => r.name + ": " + r.label + ", malignant score " + pct(clamp01(r.p_malignant))).join(". ") + ".";

    showOnly("output");
    resultCard.dataset.state = all.state;
    void output.offsetWidth; // commit the starting position so the markers slide in
    dots.forEach(([dot, v]) => { dot.style.left = v * 100 + "%"; });
    revealResult();
  }

  /* ---------- File handling ---------- */
  function resetFile() {
    currentFile = null;
    input.value = "";
    camera.value = "";
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = null;
    previewImg.removeAttribute("src");
    previewImg.hidden = true;
    dropzone.classList.remove("has-file");
    fileRow.classList.remove("has-file");
    fileName.textContent = "No image selected";
    fileInfo.textContent = "";
    analyzeBtn.disabled = true;
    clearBtn.hidden = true;
    badge1.classList.remove("is-done");
    showOnly("placeholder");
  }

  function setFile(file) {
    if (!file) return;

    // A rejected file never replaces an image that was already chosen.
    if (!ALLOWED_TYPES.includes(file.type)) {
      showError("Please choose a JPG, PNG or WEBP image.");
      return;
    }
    if (file.size > MAX_BYTES) {
      showError("That image is larger than " + MAX_MB + " MB. Please choose a smaller one.");
      return;
    }

    currentFile = file;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(file);
    previewImg.onload = () => {
      fileInfo.textContent = fmtSize(file.size) + " · " + previewImg.naturalWidth + " × " + previewImg.naturalHeight;
    };
    previewImg.src = previewUrl;
    previewImg.hidden = false;

    fileName.textContent = file.name;
    fileInfo.textContent = fmtSize(file.size);
    fileRow.classList.add("has-file");
    dropzone.classList.add("has-file");
    analyzeBtn.disabled = false;
    clearBtn.hidden = false;
    badge1.classList.add("is-done");
    showOnly("placeholder");
  }

  input.addEventListener("change", () => setFile(input.files[0]));
  camera.addEventListener("change", () => setFile(camera.files[0]));
  cameraBtn.addEventListener("click", () => camera.click());
  clearBtn.addEventListener("click", resetFile);

  /* ---------- Drag & drop (anywhere on the page, so a missed drop never navigates away) ---------- */
  let dragDepth = 0;
  const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files");

  window.addEventListener("dragenter", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth++;
    dropzone.classList.add("is-dragover");
  });
  window.addEventListener("dragover", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
  });
  window.addEventListener("dragleave", (e) => {
    if (!hasFiles(e)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) dropzone.classList.remove("is-dragover");
  });
  window.addEventListener("drop", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth = 0;
    dropzone.classList.remove("is-dragover");
    setFile(e.dataTransfer.files[0]);
    dropzone.scrollIntoView({ behavior: reduceMotion.matches ? "auto" : "smooth", block: "nearest" });
  });

  /* ---------- Paste an image from the clipboard ---------- */
  document.addEventListener("paste", (e) => {
    const files = e.clipboardData && e.clipboardData.files;
    if (!files || !files.length) return;
    const image = Array.from(files).find((f) => f.type.startsWith("image/"));
    if (!image) return;
    e.preventDefault();
    setFile(image);
  });

  /* ---------- Models run in this browser (see worker.js) ---------- */
  let worker = null;
  async function predict(file, family) {
    const buffer = await file.arrayBuffer();
    return new Promise((resolve, reject) => {
      const fail = () => {
        if (worker) worker.terminate();
        worker = null;
        reject(new Error("Could not start the models. Check your internet connection and try again."));
      };
      if (!worker) worker = new Worker("worker.js");
      worker.onerror = fail;
      worker.onmessage = (e) => {
        if (e.data.type === "progress") loadingMessage.textContent = e.data.text;
        else if (e.data.type === "done") resolve(e.data.data);
        else reject(new Error(e.data.message));
      };
      worker.postMessage({ buffer, family }, [buffer]);
    });
  }

  /* ---------- Submit ---------- */
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!currentFile) return;

    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Analyzing…";
    analyzeBtn.setAttribute("aria-busy", "true");
    showOnly("loading");

    try {
      const data = await predict(currentFile, selectedFamily);
      renderResult(data);
    } catch (err) {
      showError(err.message);
      revealResult();
    } finally {
      analyzeBtn.textContent = "Analyze image";
      analyzeBtn.removeAttribute("aria-busy");
      analyzeBtn.disabled = !currentFile;
    }
  });
})();
