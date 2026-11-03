"""SafeScan - redaction (burn confirmed boxes into the pixels).

Only boxes the user has CONFIRMED are passed in here. The output is a new image;
the input is never modified. 'solid' is the V1 method. 'pixelate' and 'blur' exist
only as baselines for the evaluation, because both can be partly reversed.
"""
import io
from PIL import Image, ImageFilter

STYLES = ('solid', 'pixelate', 'blur')


def _clip(box, w, h, pad):
    x0, y0, x1, y1 = box
    return (max(0, int(x0) - pad), max(0, int(y0) - pad), min(w, int(x1) + pad), min(h, int(y1) + pad))


def redact(image, boxes, style='solid', pad=4, color=(0, 0, 0), block=12, blur_radius=8):
    """Return a redacted copy of `image` (PIL). `boxes` are [x0, y0, x1, y1] in pixel coordinates."""
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}")
    out = image.convert('RGB').copy()
    w, h = out.size
    for b in boxes:
        x0, y0, x1, y1 = _clip(b, w, h, pad)
        if x1 <= x0 or y1 <= y0:
            continue
        if style == 'solid':
            out.paste(color, (x0, y0, x1, y1))
        else:
            region = out.crop((x0, y0, x1, y1))
            if style == 'pixelate':
                small = region.resize((max(1, (x1 - x0) // block), max(1, (y1 - y0) // block)), Image.BILINEAR)
                region = small.resize(region.size, Image.NEAREST)
            else:
                region = region.filter(ImageFilter.GaussianBlur(blur_radius))
            out.paste(region, (x0, y0))
    return out


def to_clean_png(image):
    """Re-encode as PNG with no metadata (EXIF, text chunks): the bytes contain only the visible pixels."""
    buf = io.BytesIO()
    Image.frombytes('RGB', image.size, image.convert('RGB').tobytes()).save(buf, 'PNG')
    return buf.getvalue()
