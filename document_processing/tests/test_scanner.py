"""Scanner: finds the page in simulated photos, filters run, the blur check rates pages correctly."""
import numpy as np
from PIL import ImageFilter
from document_processing import scanner as sc
from .photo_sim import simulate_photo, make_background


def test_finds_page_in_simulated_photos(card):
    img, _ = card
    ok = 0
    for seed in range(6):
        photo, true_corners = simulate_photo(img, 'fabric', seed)
        q = sc.find_document(photo)
        ok += q is not None and sc.quad_iou(q, true_corners, photo.size) >= 0.9
    assert ok >= 4


def test_no_page_in_empty_photo():
    from PIL import Image
    bg = make_background('dark_desk', 1200, 900, np.random.default_rng(0))
    assert sc.find_document(Image.fromarray(bg)) is None


def test_all_filters_run(card):
    img, _ = card
    for mode in sc.FILTERS:
        assert sc.enhance(img, mode).size == img.size


def test_quality_gate(card):
    img, _ = card
    assert sc.quality_check(img)['verdict'] == 'good'
    assert sc.quality_check(img.filter(ImageFilter.GaussianBlur(3)))['verdict'] == 'poor'
