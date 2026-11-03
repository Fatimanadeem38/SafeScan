"""Shared test helpers: a small fictional ID card with known field positions."""
import pytest
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = ['DejaVuSans.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                   'C:/Windows/Fonts/arial.ttf', '/Library/Fonts/Arial.ttf']


def font(size=24):
    for p in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


FIELDS = [('Holder Name:', 'Isaac Figueroa'), ('ID No:', 'DY8196001'),
          ('Date of Birth:', '05-04-1961'), ('Expiry Date:', '04-08-2025')]


@pytest.fixture
def card():
    """(image, regions): a card and the OCR regions an ideal OCR would return for it."""
    f = font(24)
    im = Image.new('RGB', (1000, 680), (246, 246, 246))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 1000, 90], fill=(0, 120, 200))
    d.rectangle([40, 130, 250, 400], fill=(205, 210, 215))
    regions = []
    for i, (label, value) in enumerate(FIELDS):
        y = 130 + i * 60
        d.text((290, y), label, font=f, fill=(90, 90, 90))
        d.text((500, y), value, font=f, fill=(20, 20, 20))
        regions.append({'text': label, 'bbox': list(d.textbbox((290, y), label, font=f)), 'confidence': 0.99})
        regions.append({'text': value, 'bbox': list(d.textbbox((500, y), value, font=f)), 'confidence': 0.99})
    return im, regions
