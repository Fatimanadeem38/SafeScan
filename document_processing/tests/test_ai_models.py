"""Slow / optional tests: need the AI page-finder file or the EasyOCR models (downloaded on first use)."""
import os
import pytest

MODEL = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'cornernet_v2.pt')


@pytest.mark.skipif(not os.path.exists(MODEL), reason='models/cornernet_v2.pt not copied yet')
def test_corner_model_loads_and_predicts(card):
    from document_processing import corner_model as cm
    img, _ = card
    corners, prob = cm.predict(cm.load(MODEL), img)
    assert corners.shape == (4, 2) and 0.0 <= prob <= 1.0


@pytest.mark.skipif(os.environ.get('RUN_OCR') != '1', reason='set RUN_OCR=1 to run (downloads EasyOCR models)')
def test_ocr_reads_card(card):
    from document_processing import ocr
    img, _ = card
    regions, _ = ocr.run_ocr(img)
    text = ' '.join(r['text'] for r in regions)
    assert 'Figueroa' in text
