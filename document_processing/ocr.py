"""SafeScan - OCR wrapper (EasyOCR, pretrained; OCR is an enabling step, not the contribution)."""
import time
import numpy as np

_READER = None


def get_reader(gpu=None):
    global _READER
    if _READER is None:
        import easyocr, torch
        _READER = easyocr.Reader(['en'], gpu=torch.cuda.is_available() if gpu is None else gpu)
    return _READER


def run_ocr(image, reader=None):
    """Return (regions, seconds). regions = [{"text", "bbox": [x0, y0, x1, y1], "confidence"}]."""
    reader = reader or get_reader()
    t0 = time.time()
    raw = reader.readtext(np.array(image.convert('RGB')))
    regions = []
    for pts, text, conf in raw:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        regions.append({"text": text, "confidence": round(float(conf), 4),
                        "bbox": [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]})
    return regions, time.time() - t0
