"""SafeScan - document scanner (find the page, flatten it, clean it up).

Steps:
  1. find_document(): find the 4 corners of the page in a photo
  2. order_corners(): put corners in order top-left, top-right, bottom-right, bottom-left
  3. flatten():       perspective correction, so the page looks scanned flat
  4. enhance():       one of the FILTERS below (like the filter strip in CamScanner)
  5. quality_check(): is the page sharp and bright enough for automatic field detection?

In the app the user can drag the corners before flattening, so a wrong automatic guess
is easy to fix. The same steps can run in the browser with OpenCV.js, so a plain
scan never has to leave the phone.
"""
import cv2
import numpy as np
from PIL import Image

# Filter strip shown to the user after scanning (CamScanner has a similar set).
# 'No Watermark' is deliberately NOT offered: a privacy app should not ship a tool for removing
# watermarks, which is exactly the protection SafeScan adds.
FILTERS = ('original', 'lighten', 'enhance', 'magic_color', 'no_shadow',
           'grayscale', 'document', 'bw', 'eco', 'invert')
FILTER_LABELS = {'original': 'Original', 'lighten': 'Lighten', 'enhance': 'Enhance',
                 'magic_color': 'Magic Color', 'no_shadow': 'No Shadow', 'grayscale': 'Grayscale',
                 'document': 'Document', 'bw': 'B&W', 'eco': 'Eco (ink saver)', 'invert': 'Invert'}


def _to_cv(image):
    return cv2.cvtColor(np.array(image.convert('RGB')), cv2.COLOR_RGB2BGR)


def _to_pil(arr):
    if arr.ndim == 2:
        return Image.fromarray(arr)
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def order_corners(pts):
    """Return corners as float32 [[tl], [tr], [br], [bl]] (clockwise from top-left on screen).
    Sorting by angle around the centre also works for pages rotated by about 45 degrees."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]                       # clockwise on screen (y axis points down)
    start = int(np.argmin(pts.sum(axis=1)))          # top-left = smallest x + y
    return np.roll(pts, -start, axis=0)


def _quads_from_contour(c, min_area):
    """All 4-corner shapes we can get from one contour (several simplification levels + a rotated box)."""
    out = []
    peri = cv2.arcLength(c, True)
    for eps in (0.02, 0.03, 0.05):
        approx = cv2.approxPolyDP(c, eps * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx) and cv2.contourArea(approx) >= min_area:
            out.append((approx.reshape(4, 2).astype(np.float32), 0.0))
    if cv2.contourArea(c) >= min_area:                     # rotated box: less exact, small penalty
        out.append((cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32), 0.08))
    return out


def _edge_support(quad, edges, samples=60):
    """Share of points along each side that lie on an edge -> (mean over sides, weakest side)."""
    h, w = edges.shape
    per_side = []
    for i in range(4):
        p, q = quad[i], quad[(i + 1) % 4]
        t = np.linspace(0.05, 0.95, samples)[:, None]
        pts = np.round(p + (q - p) * t).astype(int)
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1); pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
        per_side.append(float((edges[pts[:, 1], pts[:, 0]] > 0).mean()))
    return float(np.mean(per_side)), float(min(per_side))


def _plausible(quad, w, h):
    """Reject shapes that cannot be a page: bad angles, or hugging the photo border."""
    q = order_corners(quad)
    for i in range(4):
        a, b, c = q[i - 1], q[i], q[(i + 1) % 4]
        v1, v2 = a - b, c - b
        cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        if not 45 <= np.degrees(np.arccos(np.clip(cos, -1, 1))) <= 135:
            return False
    m = 0.03 * max(w, h)                                    # 3 or 4 corners on the border = the photo frame
    near = sum(x < m or y < m or x > w - 1 - m or y > h - 1 - m for x, y in q)
    return near < 3


MIN_SUPPORT = 0.55          # weaker edge support than this -> "no page found" (user places the corners)


def candidate_quads(image, max_side=800, min_area_frac=0.05):
    """All plausible 4-corner page shapes in the photo, each with its score.
    Returns a list of (corners in ORIGINAL pixels, edge_support 0-1, score)."""
    img = _to_cv(image)
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    frame_area, min_area = sh * sw, min_area_frac * sh * sw

    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    sat = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1], (5, 5), 0)
    kernel = np.ones((5, 5), np.uint8)
    lab = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2LAB), (5, 5), 0)
    hue_edges = cv2.Canny(lab[:, :, 1], 10, 30) | cv2.Canny(lab[:, :, 2], 10, 30)   # colour-tone edges
    maps = [cv2.Canny(gray, 20, 60), cv2.Canny(gray, 50, 150), cv2.Canny(sat, 20, 60), hue_edges]
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    maps.append(otsu)
    # edge map used for scoring: all brightness + colour edges, slightly thickened
    support_map = cv2.dilate(maps[0] | maps[2] | hue_edges | cv2.Canny(otsu, 50, 150), np.ones((3, 3), np.uint8))

    raw = []
    for m in maps:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=2)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:8]:
            if cv2.contourArea(c) < 0.97 * frame_area:
                raw += _quads_from_contour(c, min_area)

    out = []
    for q, penalty in raw:
        if not _plausible(q, sw, sh):
            continue
        mean_s, min_s = _edge_support(order_corners(q), support_map)
        support = 0.5 * mean_s + 0.5 * min_s
        score = support + 0.15 * np.sqrt(cv2.contourArea(q) / frame_area) - penalty
        out.append((order_corners(q / scale), support, score))
    return out


def find_document(image, max_side=800, min_area_frac=0.05):
    """Classic page finder. Returns the 4 page corners in ORIGINAL pixel coordinates, or None.

    1. make several edge maps (brightness, colour, bright-page mask)
    2. collect 4-corner candidate shapes from the biggest outlines in each map
    3. drop impossible shapes (strange angles, the photo border itself)
    4. score each shape by how much of its outline lies on real edges (+ a small bonus for size)
    5. keep the best; if even the best is weak, return None instead of a wrong guess"""
    good = [c for c in candidate_quads(image, max_side, min_area_frac) if c[1] >= MIN_SUPPORT]
    return max(good, key=lambda c: c[2])[0] if good else None


def flatten(image, corners, out_size=None):
    """Warp the page to a flat rectangle. out_size=(w, h); default: from the corner distances."""
    tl, tr, br, bl = order_corners(corners)
    if out_size is None:
        wdt = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
        hgt = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
        out_size = (max(wdt, 1), max(hgt, 1))
    W, H = out_size
    M = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], np.float32),
                                    np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32))
    return _to_pil(cv2.warpPerspective(_to_cv(image), M, (W, H), flags=cv2.INTER_CUBIC,
                                       borderMode=cv2.BORDER_REPLICATE))


def _paper_light(gray):
    """Estimate how bright the paper is at every point (the lighting), ignoring text and small marks.
    Small text is removed by a max-filter; a wide blur keeps only the slow change caused by light/shadow."""
    h, w = gray.shape
    small = cv2.resize(gray, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    small = cv2.dilate(small, np.ones((5, 5), np.uint8))
    sigma = max(3.0, min(small.shape) / 10)
    light = cv2.GaussianBlur(small.astype(np.float32), (0, 0), sigma)
    return np.maximum(cv2.resize(light, (w, h), interpolation=cv2.INTER_LINEAR), 1.0)


def _flatten_light(channel):
    """Remove shadows / uneven light from a grayscale page."""
    return np.clip(channel.astype(np.float32) * 255.0 / _paper_light(channel), 0, 255).astype(np.uint8)


def _stretch(arr, lo=1, hi=99):
    a, b = np.percentile(arr, lo), np.percentile(arr, hi)
    return np.clip((arr.astype(np.float32) - a) * 255.0 / max(1.0, b - a), 0, 255).astype(np.uint8)


def enhance(image, mode='document'):
    """Apply one of FILTERS. Colour filters keep colour; the others return a grayscale page."""
    if mode not in FILTERS:
        raise ValueError(f"mode must be one of {FILTERS}")
    bgr = _to_cv(image)
    if mode == 'original':
        return image.convert('RGB')
    if mode == 'invert':
        return _to_pil(255 - bgr)
    if mode == 'lighten':                                  # brighter mid-tones (gamma), colours kept
        lut = np.array([255 * (i / 255) ** 0.7 for i in range(256)], np.uint8)
        return _to_pil(cv2.LUT(bgr, lut))
    if mode == 'enhance':                                  # local contrast + sharpening, colours kept
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        blur = cv2.GaussianBlur(out, (0, 0), 1.5)
        return _to_pil(cv2.addWeighted(out, 1.6, blur, -0.6, 0))
    if mode in ('no_shadow', 'magic_color'):               # shadow removal, same gain on every colour channel
        gain = 255.0 / _paper_light(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        out = np.clip(bgr.astype(np.float32) * gain[..., None], 0, 255).astype(np.uint8)
        if mode == 'magic_color':                          # + whiter paper, stronger colours and contrast
            hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.3, 0, 255)
            out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
            lum = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            lo, hi = np.percentile(lum, 1), np.percentile(lum, 97)
            out = np.clip((out.astype(np.float32) - lo) * 255.0 / max(1.0, hi - lo), 0, 255).astype(np.uint8)
        return _to_pil(out)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if mode == 'grayscale':
        return _to_pil(gray)
    norm = cv2.normalize(_flatten_light(gray), None, 0, 255, cv2.NORM_MINMAX)
    if mode == 'document':                                 # grayscale, no shadows (best for OCR on paper)
        return _to_pil(norm)
    bw = cv2.adaptiveThreshold(norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)
    if mode == 'bw':
        return _to_pil(bw)
    return _to_pil(np.where(bw == 0, 110, 255).astype(np.uint8))   # eco: grey text instead of black


# ---------------- quality gate (before automatic field detection) ----------------
# From Notebook 09 Part D: field detection is ~99% above sharpness 0.55 and collapses to ~20% by 0.25.
# Notebook 10 refines the 'poor' limit with extra blur levels in between.
SHARPNESS_POOR, SHARPNESS_FAIR = 0.45, 0.70


def sharpness(image, n_edges=2000):
    """How sharp the text edges are, mostly independent of how much text the page has:
    mean strength of the 2000 strongest Laplacian responses (on a 1000-px-wide copy),
    divided by the page contrast. Sharp text is about 1.0 or higher; blurry text is well below 0.5."""
    g = cv2.cvtColor(_to_cv(image), cv2.COLOR_BGR2GRAY)
    s = 1000 / g.shape[1]
    g = cv2.resize(g, (1000, max(1, int(g.shape[0] * s))), interpolation=cv2.INTER_AREA).astype(np.float32)
    lap = np.abs(cv2.Laplacian(g, cv2.CV_32F)).ravel()
    n = min(n_edges, lap.size)
    top = np.partition(lap, -n)[-n:].mean()
    return float(top / max(10.0, _text_contrast(g, n)))


def _text_contrast(g, n=2000):
    """Paper brightness minus the darkness of the darkest n pixels (the ink)."""
    flat = g.ravel()
    n = min(n, flat.size)
    return float(np.percentile(flat, 90) - np.partition(flat, n - 1)[:n].mean())


def quality_check(image):
    """Is this page readable enough to protect and share?
    verdict 'good' -> normal
            'fair' -> allowed, but warn the user to check every detected field
            'poor' -> ALL protection is blocked (redaction, watermark, secure link) and the user is asked
                      to retake the scan: an unreadable copy is of no use to the receiver (locked decision)."""
    g = np.asarray(image.convert('L'), dtype=np.float32)
    sharp, bright = sharpness(image), float(g.mean())
    contrast = _text_contrast(g)
    if sharp < SHARPNESS_POOR or contrast < 40 or not 40 < bright < 250:
        verdict = 'poor'
    elif sharp < SHARPNESS_FAIR:
        verdict = 'fair'
    else:
        verdict = 'good'
    return {'sharpness': round(sharp, 3), 'brightness': round(bright, 1),
            'contrast': round(contrast, 1), 'verdict': verdict}


def scan(image, mode='document', corners=None):
    """Full scan: find (or use given) corners -> flatten -> enhance. Returns (page, corners_used)."""
    if corners is None:
        corners = find_document(image)
    if corners is None:                                # no page found: keep the whole photo
        w, h = image.size
        corners = order_corners([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    return enhance(flatten(image, corners), mode), corners


def quad_iou(a, b, size):
    """Overlap (intersection over union) of two quadrilaterals, measured on a pixel grid of `size`=(w, h)."""
    w, h = size
    s = 1000 / max(w, h)
    ma, mb = np.zeros((int(h * s) + 1, int(w * s) + 1), np.uint8), np.zeros((int(h * s) + 1, int(w * s) + 1), np.uint8)
    cv2.fillPoly(ma, [np.round(np.asarray(a) * s).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round(np.asarray(b) * s).astype(np.int32)], 1)
    union = np.logical_or(ma, mb).sum()
    return float(np.logical_and(ma, mb).sum() / union) if union else 0.0
