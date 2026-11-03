"""SafeScan document-processing modules (tested in Colab Notebooks 02-10).

    scanner         find the page, flatten it, filters, blur check (quality gate)
    corner_model    AI page-corner finder (MobileNetV3-Small, models/cornernet_v2.pt)
    ocr             EasyOCR wrapper
    field_detector  suggests sensitive fields (hybrid, OCR-tolerant)
    redaction       burns confirmed boxes into the pixels
    watermark       purpose-bound, text-safe, traceable watermark
    secure_sharing  encrypted share links (key only in the link), expiry, views, OTP, revoke
    pdf_tools       PDF in -> images; images -> flattened PDF (no text layer)
"""
