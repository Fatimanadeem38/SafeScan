"""Field detector: label matching (incl. OCR-garbled labels) and detection on an ideal OCR result."""
from document_processing import field_detector as fd


def test_labels_and_ocr_errors():
    assert fd.match_label("Date of Birth:")[0] == 'dob'
    assert fd.match_label("Valld Untll:")[0] == 'expiry_date'      # OCR read i as l
    assert fd.match_label("Dale 0l Birth:")[0] == 'dob'
    assert fd.match_label("Bank Account Number:")[0] == 'account_number'


def test_non_labels_are_ignored():
    for text in ["Account Opening Form", "Application Date:", "Applicant Signature", "Personal Information"]:
        assert fd.match_label(text) is None, text


def test_detects_all_card_values(card):
    _, regions = card
    found = {p['type'] for p in fd.detect(regions)}
    assert {'name', 'id_number', 'dob', 'expiry_date'} <= found


def test_application_date_not_flagged():
    regions = [{'text': 'Application Date:', 'bbox': [80, 100, 260, 125]},
               {'text': '2026-10-20', 'bbox': [380, 100, 500, 125]}]
    assert fd.detect(regions) == []
