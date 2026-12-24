"""Hand-crafted feature extraction for the three classical-ML models.

Everything below the "Feature code" line is copied unchanged from the training notebook
(skin_cancer_classical_ml_colab.ipynb, sections 3.1 - 3.6). The saved models were fitted on
exactly these 195 numbers per image, so do NOT edit the feature functions: even a small change
shifts the feature values and the models would silently give wrong answers.

Only the glue at the top of this file (image preparation, feature names, overlay) is new.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern   # texture
from skimage.measure import regionprops                                        # shape descriptors

# ---- Settings: must match the notebook cell "1. Load & Preprocess Data" ----------------------
IMG_SIZE = (224, 224)      # every image is resized to this size before features are computed
REMOVE_HAIR = False        # the notebook was run with hair removal OFF


def prepare_rgb(rgb):
    """Same preprocessing as the notebook's load_image(), for an RGB uint8 array that is already in memory:
    resize to 224x224 with INTER_AREA and (optionally) remove hairs."""
    rgb = cv2.resize(rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)
    return remove_hair(rgb) if REMOVE_HAIR else rgb


# =====================================================================================
# Feature code (copied unchanged from the notebook)
# =====================================================================================

def remove_hair(rgb):
    """DullRazor-style hair removal: find thin dark structures (black-hat) and inpaint them."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, hair_mask = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
    return cv2.inpaint(rgb, hair_mask, 1, cv2.INPAINT_TELEA)


CHANNELS = {"rgb": ["R", "G", "B"], "hsv": ["H", "S", "V"], "lab": ["L", "a", "b"]}
HIST_RANGES = {"rgb": [(0, 256)] * 3, "hsv": [(0, 180), (0, 256), (0, 256)]}   # OpenCV stores hue as 0-179


def to_color_spaces(rgb):
    """Convert an RGB uint8 image into the three colour spaces used by the colour features."""
    return {
        "rgb": rgb,
        "hsv": cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV),
        "lab": cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB),
    }


def channel_moments(x):
    """Mean, std, skewness and excess kurtosis of an array, computed by hand (constant channels give 0)."""
    x = x.astype(np.float32).ravel()
    mean = x.mean()
    d = x - mean
    d2 = d * d
    var = d2.mean()
    if var < 1e-8:
        return mean, 0.0, 0.0, 0.0
    std = np.sqrt(var)
    return mean, std, (d2 * d).mean() / std ** 3, (d2 * d2).mean() / var ** 2 - 3.0


def color_statistics(spaces):
    """Mean / std / skewness / kurtosis of every channel in RGB, HSV and Lab (9 channels x 4 = 36 features)."""
    f = {}
    for space, img in spaces.items():
        for c, ch in enumerate(CHANNELS[space]):
            mean, std, skw, kur = channel_moments(img[:, :, c])
            f[f"color_{space}{ch}_mean"] = mean
            f[f"color_{space}{ch}_std"] = std
            f[f"color_{space}{ch}_skew"] = skw
            f[f"color_{space}{ch}_kurt"] = kur
    return f


def color_histograms(spaces, bins=8):
    """Normalised 8-bin histograms of every RGB and HSV channel (6 channels x 8 bins = 48 features)."""
    f = {}
    for space in ("rgb", "hsv"):
        for c, ch in enumerate(CHANNELS[space]):
            lo, hi = HIST_RANGES[space][c]
            hist = cv2.calcHist([np.ascontiguousarray(spaces[space][:, :, c])], [0], None, [bins], [lo, hi]).ravel()
            hist = hist / max(hist.sum(), 1)
            for b in range(bins):
                f[f"hist_{space}{ch}_{b}"] = hist[b]
    return f


def segment_lesion(rgb):
    """Return a boolean mask (True = lesion) using Otsu thresholding on the Lab lightness channel."""
    lightness = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 0]
    lightness = cv2.GaussianBlur(lightness, (7, 7), 0)
    _, binary = cv2.threshold(lightness, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    h, w = binary.shape
    if n <= 1:                                      # nothing found
        return np.zeros((h, w), dtype=bool)

    # Share of the image frame (outermost pixel rows and columns) covered by each dark region.
    # A region that hugs the whole frame is a dark vignette, not a lesion.
    frame = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    frame_share = np.bincount(frame, minlength=n) / len(frame)

    half_diag = 0.5 * np.hypot(h, w)
    candidates = []                                 # (region id, score, frame share)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 0.01 * h * w:                     # ignore tiny regions
            continue
        dist_to_center = np.hypot(centroids[i][0] - w / 2, centroids[i][1] - h / 2) / half_diag
        score = area * (1.0 - dist_to_center) * (0.5 if frame_share[i] > 0 else 1.0)
        candidates.append((i, score, frame_share[i]))
    if not candidates:                              # only tiny regions: take the largest one
        candidates = [(1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])), 1.0, 0.0)]

    not_vignette = [c for c in candidates if c[2] < 0.4]
    best = max(not_vignette or candidates, key=lambda c: c[1])[0]

    region = labels == best
    filled = ndi.binary_fill_holes(region)
    # Filling a ring-shaped region would turn it into "the whole image", so keep the unfilled region in that case
    return region if (filled.mean() > 0.85 and region.mean() < 0.85) else filled


def overlay_contour(rgb, mask, color=(0, 255, 0)):
    """Draw the lesion outline on a copy of the image."""
    out = rgb.copy()
    contours = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    cv2.drawContours(out, contours, -1, color, 2)
    return out


# Six colours that dermatologists look for inside a melanoma (approximate RGB values)
PALETTE = {
    "white": (240, 240, 240), "red": (190, 40, 40), "light_brown": (205, 150, 100),
    "dark_brown": (100, 65, 35), "blue_gray": (95, 115, 135), "black": (15, 15, 15),
}
PALETTE_RGB = np.array(list(PALETTE.values()), dtype=np.float32)


def lesion_color_features(spaces, mask):
    """Lab colour inside the lesion, outside it, and the contrast between them (3 channels x 4 = 12 features)."""
    lab = spaces["lab"].astype(np.float32)
    inside = lab[mask] if mask.any() else lab.reshape(-1, 3)             # fall back to the whole image
    outside = lab[~mask] if (~mask).any() else lab.reshape(-1, 3)
    f = {}
    for c, ch in enumerate(CHANNELS["lab"]):
        f[f"lesion_{ch}_inside_mean"] = inside[:, c].mean()
        f[f"lesion_{ch}_inside_std"] = inside[:, c].std()
        f[f"lesion_{ch}_outside_mean"] = outside[:, c].mean()
        f[f"lesion_{ch}_contrast"] = inside[:, c].mean() - outside[:, c].mean()
    return f


def color_variegation_features(spaces, mask):
    """Share of lesion pixels closest to each of the six palette colours, number of colours, hue entropy (8 features)."""
    rgb = spaces["rgb"]
    pixels = rgb[mask] if mask.any() else rgb.reshape(-1, 3)
    pixels = pixels[:: max(len(pixels) // 3000, 1)].astype(np.float32)           # at most ~3000 pixels
    dist = np.linalg.norm(pixels[:, None, :] - PALETTE_RGB[None, :, :], axis=2)
    share = np.bincount(dist.argmin(axis=1), minlength=len(PALETTE)) / len(pixels)

    f = {f"variegation_{name}": share[i] for i, name in enumerate(PALETTE)}
    f["variegation_n_colors"] = float((share > 0.05).sum())                      # colours covering > 5 % of the lesion

    hue = spaces["hsv"][:, :, 0]
    hue = hue[mask] if mask.any() else hue.ravel()
    hist, _ = np.histogram(hue, bins=18, range=(0, 180))
    p = hist / max(hist.sum(), 1)
    p = p[p > 0]
    f["variegation_hue_entropy"] = float(-(p * np.log2(p)).sum()) + 0.0         # high = many different hues (+0.0 avoids "-0.0")
    return f


SHAPE_NAMES = (
    ["area_ratio", "perimeter_ratio", "equiv_diameter", "major_axis", "minor_axis", "axis_ratio",     # D: size
     "eccentricity", "solidity", "extent", "compactness", "convexity",                                 # B: border
     "asym_major", "asym_minor", "asym_mean",                                                          # A: asymmetry
     "centroid_dx", "centroid_dy", "border_grad_mean", "border_grad_std"]
    + [f"hu{i}" for i in range(1, 8)]                                                                  # Hu moments
)


def gradient_magnitude(gray):
    """Sobel gradient magnitude of the (slightly blurred) grey image."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def asymmetry_scores(mask):
    """Rotate the lesion so its principal axes line up with the image axes, mirror it along each axis and
    measure how much of it does not overlap its mirror image (0 = perfectly symmetric, 1 = nothing overlaps)."""
    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()
    eigvals, eigvecs = np.linalg.eigh(np.cov(np.vstack([xs - cx, ys - cy])))
    major = eigvecs[:, np.argmax(eigvals)]
    angle = np.degrees(np.arctan2(major[1], major[0]))

    pad = max(mask.shape) // 2                                   # padding so rotation never cuts the lesion
    padded = np.pad(mask.astype(np.uint8), pad)
    rot_matrix = cv2.getRotationMatrix2D((cx + pad, cy + pad), angle, 1.0)
    rotated = cv2.warpAffine(padded, rot_matrix, padded.shape[::-1], flags=cv2.INTER_NEAREST)

    ys, xs = np.nonzero(rotated)
    if len(ys) == 0:
        return 0.0, 0.0
    crop = rotated[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(bool)
    area = crop.sum()
    asym_major = 1.0 - (crop & crop[:, ::-1]).sum() / area       # mirror left-right
    asym_minor = 1.0 - (crop & crop[::-1, :]).sum() / area       # mirror top-bottom
    return float(asym_major), float(asym_minor)


def shape_features(mask, grad):
    """Size, border-irregularity and asymmetry descriptors of the lesion mask (25 features)."""
    f = {f"shape_{name}": 0.0 for name in SHAPE_NAMES}           # stays all zeros if no lesion was found
    h, w = mask.shape
    mask_u8 = mask.astype(np.uint8)
    area = float(mask_u8.sum())
    if area < 20:
        return f

    contour = max(cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2], key=cv2.contourArea)
    perimeter = max(cv2.arcLength(contour, True), 1.0)
    hull_perimeter = cv2.arcLength(cv2.convexHull(contour), True)
    props = regionprops(mask_u8)[0]
    major, minor = props.axis_major_length, max(props.axis_minor_length, 1e-6)
    asym_major, asym_minor = asymmetry_scores(mask)
    cy, cx = props.centroid
    size = float(max(h, w))

    # Border sharpness: gradient strength in a thin ring around the lesion edge, relative to the whole image
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ring = (cv2.dilate(mask_u8, kernel) - cv2.erode(mask_u8, kernel)) > 0
    ring_grad = grad[ring] / (grad.mean() + 1e-6) if ring.any() else np.zeros(1)   # empty ring: lesion fills the image

    hu = cv2.HuMoments(cv2.moments(mask_u8, binaryImage=True)).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)             # log scale: raw Hu moments span many orders of magnitude

    values = {
        "area_ratio": area / (h * w),                            # D
        "perimeter_ratio": perimeter / (h + w),
        "equiv_diameter": np.sqrt(4.0 * area / np.pi) / size,
        "major_axis": major / size,
        "minor_axis": minor / size,
        "axis_ratio": minor / max(major, 1e-6),
        "eccentricity": props.eccentricity,                      # B
        "solidity": props.solidity,                              # lesion area / convex-hull area
        "extent": props.extent,                                  # lesion area / bounding-box area
        "compactness": perimeter ** 2 / (4.0 * np.pi * area),    # 1 for a circle, larger = more irregular
        "convexity": hull_perimeter / perimeter,                 # 1 for a convex shape, smaller = ragged border
        "asym_major": asym_major,                                # A
        "asym_minor": asym_minor,
        "asym_mean": 0.5 * (asym_major + asym_minor),
        "centroid_dx": (cx - w / 2) / w,
        "centroid_dy": (cy - h / 2) / h,
        "border_grad_mean": ring_grad.mean(),                    # B: sharp (high) vs blurred (low) edge
        "border_grad_std": ring_grad.std(),
    }
    for i in range(7):
        values[f"hu{i + 1}"] = hu[i]
    f.update({f"shape_{k}": float(v) for k, v in values.items()})
    return f


def glcm_features(gray, levels=32, distances=(1, 2, 4)):
    """Grey-Level Co-occurrence Matrix statistics (6 properties x 3 distances = 18 features).
    The grey image is quantised to 32 levels; each property is averaged over 4 directions."""
    quantised = (gray.astype(np.uint16) * levels // 256).astype(np.uint8)
    glcm = graycomatrix(quantised, distances=list(distances), angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=levels, symmetric=True, normed=True)
    f = {}
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"):
        per_distance = graycoprops(glcm, prop).mean(axis=1)
        for d, v in zip(distances, per_distance):
            f[f"glcm_{prop}_d{d}"] = v
    return f


def lbp_features(gray):
    """Histograms of uniform Local Binary Patterns at two scales (10 + 18 = 28 features)."""
    f = {}
    for P, R in ((8, 1), (16, 2)):
        lbp = local_binary_pattern(gray, P, R, method="uniform")
        hist, _ = np.histogram(lbp, bins=P + 2, range=(0, P + 2))
        hist = hist / hist.sum()
        for b in range(P + 2):
            f[f"lbp_P{P}_{b}"] = hist[b]
    return f


# A small bank of Gabor filters: 4 orientations x 2 wavelengths
GABOR_BANK = {
    (t, wavelength): cv2.getGaborKernel((21, 21), 4.0, np.pi * t / 4, wavelength, 0.5, 0, ktype=cv2.CV_32F)
    for t in range(4) for wavelength in (4, 8)
}


def gabor_features(gray):
    """Mean absolute response and std of each Gabor filter (8 filters x 2 = 16 features)."""
    g = gray.astype(np.float32) / 255.0
    f = {}
    for (t, wavelength), kernel in GABOR_BANK.items():
        response = cv2.filter2D(g, cv2.CV_32F, kernel)
        f[f"gabor_t{t}_w{wavelength}_mean"] = np.abs(response).mean()
        f[f"gabor_t{t}_w{wavelength}_std"] = response.std()
    return f


def edge_features(gray, grad):
    """Global edge / sharpness descriptors (4 features)."""
    edges = cv2.Canny(gray, 50, 150)
    return {
        "edge_grad_mean": grad.mean(),
        "edge_grad_std": grad.std(),
        "edge_canny_density": (edges > 0).mean(),
        "edge_laplacian_var": cv2.Laplacian(gray, cv2.CV_64F).var(),
    }


def extract_features_from_rgb(rgb):
    """Every manual feature of one preprocessed RGB image, as an ordered dict {feature name: value}."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    spaces = to_color_spaces(rgb)
    mask = segment_lesion(rgb)
    grad = gradient_magnitude(gray)

    feats = {}
    feats.update(color_statistics(spaces))                  # 3.1
    feats.update(color_histograms(spaces))                  # 3.1
    feats.update(lesion_color_features(spaces, mask))       # 3.3
    feats.update(color_variegation_features(spaces, mask))  # 3.3
    feats.update(shape_features(mask, grad))                # 3.4
    feats.update(glcm_features(gray))                       # 3.5
    feats.update(lbp_features(gray))                        # 3.5
    feats.update(gabor_features(gray))                      # 3.5
    feats.update(edge_features(gray, grad))                 # 3.6
    return feats


def to_vector(feats):
    """Ordered feature dict -> float32 vector (NaN / inf, e.g. from a blank image, become 0)."""
    vec = np.fromiter(feats.values(), dtype=np.float64, count=len(feats))
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# =====================================================================================
# Glue used by the web app
# =====================================================================================
FEATURE_NAMES = list(extract_features_from_rgb(np.full(IMG_SIZE + (3,), 128, dtype=np.uint8)).keys())
N_FEATURES = len(FEATURE_NAMES)      # 195 for the models in this project


def rgb_from_bgr(bgr):
    """An image as OpenCV reads it (BGR uint8) -> the prepared RGB image. This is the notebook's load_image(),
    split at the point where cv2.imread() has returned."""
    return prepare_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def load_image_bytes(data):
    """Decode an uploaded file exactly like the notebook did (cv2.imread = IMREAD_COLOR) and prepare it.
    Returns None if OpenCV cannot decode the file."""
    bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    return None if bgr is None else rgb_from_bgr(bgr)


def analyse(rgb):
    """Feature vector (float32, shape (N_FEATURES,)) and lesion mask of one prepared RGB image.
    Same steps as predict_skin_cancer() in the notebook, including its feature-order check."""
    feats = extract_features_from_rgb(rgb)
    assert list(feats.keys()) == FEATURE_NAMES, "feature order differs from the one the models were trained with"
    return to_vector(feats), segment_lesion(rgb)


def overlay_jpeg(rgb, mask, quality=85):
    """The image with the lesion outline drawn on it, as JPEG bytes (for the result card). None if encoding fails."""
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(overlay_contour(rgb, mask), cv2.COLOR_RGB2BGR),
                           [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else None
