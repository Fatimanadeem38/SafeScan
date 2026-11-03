"""SafeScan - PDF input/output.

PDF in : every page is turned into an image, so it goes through the same pipeline as photos.
PDF out: pages are saved as IMAGES ONLY (a "flattened" PDF). There is no hidden text layer,
         so text under a black box cannot be copied or extracted afterwards. Leaving the text
         layer under a drawn box is the most common real-world redaction mistake.
"""
import io
from PIL import Image


def pdf_to_images(pdf_bytes, dpi=200):
    import pymupdf
    doc = pymupdf.open(stream=pdf_bytes, filetype='pdf')
    pages = []
    for page in doc:
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        pages.append(Image.frombytes('RGB', (pix.width, pix.height), pix.samples))
    return pages


def images_to_pdf(images, dpi=200):
    """Flattened PDF: one image per page, no text layer, no metadata."""
    imgs = [im.convert('RGB') for im in images]
    buf = io.BytesIO()
    imgs[0].save(buf, 'PDF', save_all=True, append_images=imgs[1:], resolution=dpi)
    return buf.getvalue()


def extract_text(pdf_bytes):
    import pymupdf
    return ''.join(page.get_text() for page in pymupdf.open(stream=pdf_bytes, filetype='pdf'))
