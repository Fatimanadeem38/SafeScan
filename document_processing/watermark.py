"""SafeScan - purpose-bound watermarking.

A visible, semi-transparent, diagonal watermark tiled across the whole page:
    "For ABC University Admission Only · Ali Khan · 2026-10-30 · ID 7K3MQ9XP"
Each share gets its own share ID, so a leaked copy can be traced back to the share.

Claims are limited to deterrence, tamper evidence and traceability. A visible
watermark CAN be removed with enough editing effort; Notebook 06 measures how
much effort that takes.
"""
import secrets
from datetime import date as _date
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

SAFE_ALPHABET = '23456789ABCDEFGHJKLMNPQRSTUVWXYZ'   # no 0/O or 1/I: easier to read back
DEFAULT_COLOR = (0, 110, 220)                         # azure
FONT_PATHS = ['/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',          # Linux / Colab
              '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',
              'C:/Windows/Fonts/arialbd.ttf', 'C:/Windows/Fonts/segoeuib.ttf',  # Windows
              '/Library/Fonts/Arial Bold.ttf', 'DejaVuSans-Bold.ttf']           # macOS / fallback


def new_share_id(n=8):
    return ''.join(secrets.choice(SAFE_ALPHABET) for _ in range(n))


def watermark_text(purpose, receiver=None, on_date=None, share_id=None):
    parts = [f"For {purpose} Only"]
    if receiver:
        parts.append(receiver)
    parts.append((on_date or _date.today()).isoformat() if not isinstance(on_date, str) else on_date)
    if share_id:
        parts.append(f"ID {share_id}")
    return '  ·  '.join(parts)


def _font(size):
    for p in FONT_PATHS:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


# Style presets compared in Notebook 06 v2.
# 'light' is the original V1 style. The outline styles add a thin, darker edge around each letter:
# the edge stays visible after brightening, while the faint fill keeps the page readable.
STYLES = {
    'light':        dict(color=(0, 110, 220), opacity=0.18),
    'dark':         dict(color=(0, 45, 120),  opacity=0.18),
    'outline_blue': dict(color=(0, 110, 220), opacity=0.08, stroke_opacity=0.65),
    'outline_grey': dict(color=(40, 40, 40),  opacity=0.05, stroke_opacity=0.65),
    # Same as outline_grey, but never drawn on or right next to the document's own text,
    # so the letters the receiver needs to read stay clean.
    'outline_grey_safe': dict(color=(40, 40, 40), opacity=0.05, stroke_opacity=0.65, text_safe=True),
}


def apply_watermark(image, text, layout='tiled', opacity=0.18, angle=30, color=DEFAULT_COLOR,
                    rel_size=0.04, spacing=1.8, stroke_opacity=0.0, style=None, text_safe=False):
    """Return a watermarked copy of `image`.

    layout='tiled'  : text repeated over the whole page at `angle` degrees (V1 method)
    layout='corner' : one horizontal line in the bottom-right corner (baseline for evaluation)
    stroke_opacity  : >0 draws a thin outline around each letter at this opacity
    style           : name of a preset in STYLES (overrides color / opacity / stroke_opacity)
    """
    if style:
        p = STYLES[style]
        color, opacity, stroke_opacity = p['color'], p['opacity'], p.get('stroke_opacity', 0.0)
        text_safe = p.get('text_safe', False)
    base = image.convert('RGB')
    W, H = base.size
    size = max(14, int(min(W, H) * rel_size))
    font = _font(size)
    alpha = int(round(255 * opacity))
    tb = ImageDraw.Draw(Image.new('L', (1, 1))).textbbox((0, 0), text, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    sw = max(1, round(size * 0.05)) if stroke_opacity > 0 else 0
    ink = dict(fill=color + (alpha,), stroke_width=sw, stroke_fill=color + (int(round(255 * stroke_opacity)),))

    if layout == 'corner':
        m = int(size * 0.6)
        while tw > W - 2 * m and size > 10:              # shrink until the line fits the page width
            size -= 2
            font = _font(size)
            tb = ImageDraw.Draw(Image.new('L', (1, 1))).textbbox((0, 0), text, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
        layer = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(layer).text((W - tw - m, H - th - m - tb[1]), text, font=font, **ink)
    elif layout == 'tiled':
        D = int((W ** 2 + H ** 2) ** 0.5) + 2                # the page diagonal: covers the page at any angle
        layer = Image.new('RGBA', (D, D), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        step_x, step_y = int(tw + size * 2), int(th * spacing + size)
        for row, y in enumerate(range(0, D, step_y)):
            offset = (row % 2) * step_x // 2                 # brick pattern: no straight gap to crop along
            for x in range(-step_x + offset, D, step_x):
                d.text((x, y), text, font=font, **ink)
        layer = layer.rotate(angle, resample=Image.BILINEAR)
        left, top = (D - W) // 2, (D - H) // 2
        layer = layer.crop((left, top, left + W, top + H))
    else:
        raise ValueError("layout must be 'tiled' or 'corner'")

    if text_safe:
        # Remove the watermark from dark document content (text, lines) plus a small gap around it.
        # (same result as growing the text mask 1 px at a time, but one fast OpenCV call)
        dark = (np.asarray(base.convert('L')) < 160).astype(np.uint8) * 255
        r = max(3, int(size * 0.3))                          # ~8 px gap on cards, ~14 px on forms
        keep_out = cv2.dilate(dark, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
        a = np.asarray(layer.getchannel('A'))
        layer.putalpha(Image.fromarray(np.where(keep_out > 0, 0, a).astype(np.uint8)))

    out = base.convert('RGBA')
    out.alpha_composite(layer)
    return out.convert('RGB')


# ---------------- verification (used to trace a leaked copy) ----------------

def isolate(image, color=DEFAULT_COLOR):
    """Separate the coloured watermark from black/grey document text.
    Colour (chroma) decides WHERE the watermark is; brightness (luma) gives the sharp letter shapes,
    because JPEG keeps luma at full resolution but blurs colour. Returns grayscale with the watermark
    dark on white, or None if the image has no colour left (e.g. converted to grayscale)."""
    rgb = image.convert('RGB')
    a = np.asarray(rgb, dtype=np.float32)
    chroma = a - a.mean(axis=2, keepdims=True)
    u = np.array(color, np.float32) - np.mean(color)
    strength = np.linalg.norm(u)
    if strength < 30:                             # grey watermark: no colour to separate on
        return None
    u /= strength
    score = np.clip((chroma * u).sum(axis=2), 0, None)
    # Semi-transparent watermark pixels have weak-to-medium colour (score = opacity x strength).
    # Solid coloured design elements (e.g. a blue header bar) are near full strength and are excluded.
    mask = (score > 6) & (score < 0.8 * strength)
    if mask.mean() < 0.002:
        return None
    luma = np.asarray(rgb.convert('L'), dtype=np.float32)
    lo, top = np.percentile(luma[mask], 2), np.percentile(luma, 99)
    stretched = np.clip((luma - lo) / max(1.0, top - lo) * 255, 0, 255)
    out = np.where(mask, stretched, 255)
    return ImageOps.autocontrast(Image.fromarray(out.astype(np.uint8), 'L'), cutoff=0.5)


def candidate_views(image, angle, color=DEFAULT_COLOR):
    """Views of a suspect image in which the watermark text is horizontal and high-contrast."""
    views = []
    iso = isolate(image, color)
    if iso is not None:
        views.append(('isolated', iso.rotate(-angle, expand=True, fillcolor=255)))
    gray = ImageOps.autocontrast(image.convert('L'), cutoff=1)
    views.append(('grayscale', gray.rotate(-angle, expand=True, fillcolor=255)))
    return views


def _compact(s):
    return ''.join(c for c in s.upper() if c.isalnum())


def id_score(share_id, texts):
    """Best similarity (0-100) of `share_id` to any same-length window of the OCR texts."""
    from rapidfuzz import fuzz
    best = 0.0
    for t in texts:
        t = _compact(t)
        if share_id in t:
            return 100.0
        n = len(share_id)
        for i in range(0, max(0, len(t) - n) + 1):
            best = max(best, fuzz.ratio(share_id, t[i:i + n]))
    return best


def verify(image, share_id, angle, ocr_fn, color=DEFAULT_COLOR, threshold=85):
    """Try to read `share_id` back from a (possibly attacked) copy.
    ocr_fn(PIL image) -> list of text strings. Returns (found, score, view_used)."""
    best = (False, 0.0, None)
    for name, view in candidate_views(image, angle, color):
        s = id_score(share_id, ocr_fn(view))
        if s > best[1]:
            best = (s >= threshold, s, name)
        if s >= threshold:
            break
    return best
