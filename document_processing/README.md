# document_processing

The SafeScan image and security modules, moved from the Colab notebooks (02–10) into plain Python.
Django will call these functions; they don't depend on Django.

| Module | Main functions | Tested in |
|---|---|---|
| `scanner.py` | `find_document`, `flatten`, `enhance` (10 filters), `quality_check`, `scan` | Notebook 09 |
| `corner_model.py` | `load`, `predict`, `find_document_ai` | Notebook 10 v2 |
| `ocr.py` | `get_reader`, `run_ocr` | Notebooks 02–04 |
| `field_detector.py` | `detect`, `match_label` | Notebook 04 v3 |
| `redaction.py` | `redact`, `to_clean_png` | Notebook 05 v2 |
| `watermark.py` | `watermark_text`, `apply_watermark(style='outline_grey_safe')`, `verify` | Notebook 06 v3 |
| `secure_sharing.py` | `ShareService` (prototype; Django models replace its SQLite part) | Notebook 07 |
| `pdf_tools.py` | `pdf_to_images`, `images_to_pdf`, `extract_text` | Notebook 08 |

Changes since the notebooks: the text-safe watermark is 3–5x faster (same pixels), PDF code uses
`import pymupdf`, and Windows font paths were added.

## Run the tests (from the project root, with `env` active)

    python -m pytest document_processing -q

Two tests are skipped until you set them up:
- AI page finder: copy `cornernet_v2.pt` from Drive (`privydoc/models/`) into `models/`
- OCR: `set RUN_OCR=1` first (EasyOCR downloads ~100 MB of models the first time)
