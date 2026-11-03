"""Watermark: styles render, the text-safe style never touches document text, share IDs are matched."""
import numpy as np
from document_processing import watermark as wm


def test_text_safe_keeps_text_pixels(card):
    img, _ = card
    text = wm.watermark_text('ABC University Admission', 'Ali Khan', '2026-10-30', wm.new_share_id())
    out = wm.apply_watermark(img, text, style='outline_grey_safe')
    a, b = np.asarray(img.convert('L')).astype(int), np.asarray(out.convert('L')).astype(int)
    ink = a < 160
    assert (np.abs(b - a)[ink] > 3).mean() == 0.0                    # letters untouched
    assert (np.abs(b - a) > 3).mean() > 0.02                         # but the watermark is there


def test_all_styles_render(card):
    img, _ = card
    for style in wm.STYLES:
        assert wm.apply_watermark(img, 'For Test Only', style=style).size == img.size


def test_share_id_matching():
    sid = 'K7M2QX9P'
    assert wm.id_score(sid, ['For X Only', f'ID {sid}']) == 100
    assert wm.id_score(sid, ['nothing here']) < 85
    assert all(c not in wm.SAFE_ALPHABET for c in '01IO')
