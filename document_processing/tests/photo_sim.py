"""Photo simulator for tests: puts a document on a table with tilt, light, shadow and blur."""
from PIL import Image
import cv2
import numpy as np

BACKGROUNDS = ['wood', 'dark_desk', 'fabric', 'light_table']

def make_background(kind, W, H, rng):
    if kind == 'wood':
        x = np.linspace(0, 1, W)[None, :] * rng.uniform(20, 40)
        y = np.linspace(0, 1, H)[:, None]
        g = (np.sin(x + 3 * np.sin(y * rng.uniform(3, 8))) * 0.5 + 0.5)
        base = np.array([rng.uniform(90, 140), rng.uniform(60, 90), rng.uniform(30, 55)])
        arr = base[None, None, :] * (0.75 + 0.35 * g[..., None])
    elif kind == 'dark_desk':
        arr = np.full((H, W, 3), rng.uniform(25, 60))
    elif kind == 'fabric':
        c = np.array([rng.uniform(40, 200) for _ in range(3)])
        arr = c[None, None, :] + rng.normal(0, 12, (H, W, 1))
    else:   # light_table: hard case, page and table both bright
        arr = np.full((H, W, 3), rng.uniform(185, 215))
    arr = arr + rng.normal(0, 4, (H, W, 3))
    return np.clip(arr, 0, 255).astype(np.uint8)

def simulate_photo(doc, kind, seed):
    """Put `doc` (PIL) on a background with random perspective, light and blur.
    Returns (photo PIL, true corners [[tl],[tr],[br],[bl]] in photo pixels)."""
    rng = np.random.default_rng(seed)
    dw, dh = doc.size
    landscape = dw > dh
    W, H = (1600, 1200) if landscape else (1200, 1600)
    bg = make_background(kind, W, H, rng)
    fill = rng.uniform(0.55, 0.8)                         # page covers this much of the frame width/height
    s = min(W * fill / dw, H * fill / dh)
    cw, ch = dw * s, dh * s
    cx, cy = W / 2 + rng.uniform(-0.06, 0.06) * W, H / 2 + rng.uniform(-0.06, 0.06) * H
    base = np.array([[cx - cw / 2, cy - ch / 2], [cx + cw / 2, cy - ch / 2],
                     [cx + cw / 2, cy + ch / 2], [cx - cw / 2, cy + ch / 2]])
    ang = np.deg2rad(rng.uniform(-12, 12))
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    pts = (base - [cx, cy]) @ R.T + [cx, cy]
    pts += rng.uniform(-0.07, 0.07, (4, 2)) * [cw, ch]     # perspective: each corner moves a bit
    src = np.array([[0, 0], [dw - 1, 0], [dw - 1, dh - 1], [0, dh - 1]], np.float32)
    M = cv2.getPerspectiveTransform(src, pts.astype(np.float32))
    d = cv2.cvtColor(np.array(doc.convert('RGB')), cv2.COLOR_RGB2BGR)
    warped = cv2.warpPerspective(d, M, (W, H), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((dh, dw), 255, np.uint8), M, (W, H))
    bgb = cv2.cvtColor(bg, cv2.COLOR_RGB2BGR)
    out = np.where(mask[..., None] > 127, warped, bgb).astype(np.float32)
    # uneven light + a soft shadow
    gx, gy = np.meshgrid(np.linspace(0, 1, W), np.linspace(0, 1, H))
    a, b = rng.uniform(-0.25, 0.25, 2)
    light = 1 + a * (gx - 0.5) + b * (gy - 0.5)
    sx, sy = rng.uniform(0, W), rng.uniform(0, H)
    shadow = 1 - rng.uniform(0.15, 0.35) * np.exp(-(((gx * W - sx) ** 2 + (gy * H - sy) ** 2) / (2 * (0.25 * W) ** 2)))
    out = np.clip(out * (light * shadow)[..., None] + rng.normal(0, 3, out.shape), 0, 255).astype(np.uint8)
    out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 1.3))
    ok, enc = cv2.imencode('.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(70, 90))])
    photo = Image.fromarray(cv2.cvtColor(cv2.imdecode(enc, 1), cv2.COLOR_BGR2RGB))
    return photo, pts.astype(np.float32)
