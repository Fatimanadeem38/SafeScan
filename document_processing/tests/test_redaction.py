"""Redaction: boxes are burned into the pixels, the original is untouched, output has no metadata."""
import io
from PIL import Image
from document_processing import redaction as rd


def test_solid_box_and_original_unchanged(card):
    img, _ = card
    before = img.copy()
    out = rd.redact(img, [[500, 130, 700, 160]], style='solid', pad=0)
    assert out.getpixel((600, 145)) == (0, 0, 0)
    assert img.tobytes() == before.tobytes()                        # input not modified


def test_png_has_no_metadata(card):
    img, _ = card
    png = rd.to_clean_png(rd.redact(img, [[0, 0, 10, 10]]))
    im = Image.open(io.BytesIO(png))
    assert im.format == 'PNG' and not im.info.get('exif') and len(im.text) == 0
