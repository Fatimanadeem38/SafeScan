"""PDF: flattened output has no text layer, so nothing can be copied out after redaction."""
import pytest
pytest.importorskip('pymupdf')
from document_processing import pdf_tools as pt


def test_flattened_pdf_has_no_text(card):
    img, _ = card
    pdf = pt.images_to_pdf([img, img])
    assert pt.extract_text(pdf).strip() == ''
    pages = pt.pdf_to_images(pdf, dpi=72)
    assert len(pages) == 2
