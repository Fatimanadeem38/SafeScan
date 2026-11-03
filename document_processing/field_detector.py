"""SafeScan - sensitive-field detection (V1: hybrid, OCR-tolerant).

Input:  OCR regions  [{"text": str, "bbox": [x0, y0, x1, y1], "confidence": float}, ...]
Output: suggestions  [{"type": str, "bbox": [x0, y0, x1, y1], "source": str}, ...]

Suggestions only. The user reviews and confirms before anything is redacted.
Chosen by ablation (Notebook 04 v3): keyword context + OCR-tolerant labels +
regex for structured values + date-context rule. NER was rejected (more false
redactions, ~18x slower, negligible recall gain).
"""
import re
import numpy as np
from rapidfuzz import fuzz

LEXICON = {
    'name':           ['name', 'full name', 'holder name', 'applicant name'],
    'id_number':      ['id no', 'id number', 'identity no', 'document no', 'cnic', 'passport no', 'national id'],
    'dob':            ['date of birth', 'dob', 'birth date', 'born'],
    'address':        ['address', 'residential address', 'permanent address', 'home address'],
    'phone':          ['phone', 'mobile no', 'mobile', 'contact no', 'tel', 'telephone'],
    'email':          ['email', 'e mail address', 'e mail'],
    'issue_date':     ['date of issue', 'issue date', 'issued on'],
    'expiry_date':    ['date of expiry', 'expiry date', 'valid until', 'expires'],
    'account_number': ['account no', 'bank account number', 'iban', 'account number'],
}
LABEL_THRESHOLD = 80
DATE_HINTS = {'birth': 'dob', 'born': 'dob', 'issue': 'issue_date', 'issued': 'issue_date',
              'expir': 'expiry_date', 'valid': 'expiry_date'}

_CANON = str.maketrans({'l': 'i', '1': 'i', '0': 'o', '5': 's', '8': 'b'})


def norm(s):
    return ' '.join(re.sub(r'[^a-z0-9 ]', ' ', s.lower()).split())


def canon(s):
    """Fold characters OCR confuses in labels: 'Valld Untll' -> 'vaiid untii' == canon('valid until')."""
    return norm(s.replace('@', 'o').replace('|', 'i')).translate(_CANON)


_LEX_C = {f: [(lab, canon(lab)) for lab in labs] for f, labs in LEXICON.items()}
_HINTS_C = [(canon(w), t) for w, t in DATE_HINTS.items()]


def match_label(text):
    """Return (field_type, lexicon_label) if the region starts with a known label, else None."""
    words, best = canon(text).split(), None
    for ftype, labs in _LEX_C.items():
        for lab, lab_c in labs:
            head = ' '.join(words[:len(lab_c.split())])
            if head == lab_c:
                score = 101
            elif len(lab_c) >= 6:
                score = fuzz.ratio(head, lab_c)
            else:
                continue
            if score >= LABEL_THRESHOLD and (best is None or (score, len(lab)) > best[0]):
                best = ((score, len(lab)), ftype, lab)
    return (best[1], best[2]) if best else None


def date_hint(text):
    for w in canon(text).split():
        if len(w) < 4:
            continue
        for h, t in _HINTS_C:
            if w[:len(h)] == h or fuzz.ratio(w, h) >= 75:
                return t
    return None


def split_value(r, lab):
    """If a region holds 'Label: value', return (value_box, value_text); else None."""
    text, t = r['text'], norm(r['text'])
    rem = t[len(lab):].strip()
    if not re.search(r'[a-z0-9]', rem):
        return None
    x0, y0, x1, y1 = r['bbox']
    cut = text.index(':') + 1 if ':' in text else int(len(text) * len(lab) / max(len(t), 1))
    frac = cut / max(len(text), 1)
    return [int(x0 + frac * (x1 - x0)), y0, x1, y1], text[cut:].strip()


def digit_fix(s):
    core = re.sub(r'\W', '', s)
    if core and sum(c.isdigit() for c in core) >= max(3, 0.5 * len(core)):
        return s.translate(str.maketrans({'O': '0', 'o': '0', 'l': '1', 'I': '1', 'i': '1', 'S': '5'}))
    return s


RX = [
    ('email',          re.compile(r'[A-Za-z0-9._%+-]+\s?@\s?[A-Za-z0-9.-]+\.[A-Za-z]{2,}')),
    ('date',           re.compile(r'\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b|\b\d{4}-\d{1,2}-\d{1,2}\b|\b\d{1,2}\s[A-Za-z]{3,9}\s\d{4}\b')),
    ('id_number',      re.compile(r'\b\d{5}-\d{7}-\d\b|\b[A-Z]{2}\d{7}\b|\bID-?\d{6,10}\b|\b\d{4}-\d{4}-\d{4}\b')),
    ('account_number', re.compile(r'\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b|\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b|\b\d{12,}\b')),
    ('phone',          re.compile(r'(\+\d{1,3}[\s-]?)?\(?\d{2,4}\)?[\s-]?\d{3,4}[\s-]?\d{3,7}')),
]


def regex_type(text):
    for ftype, rx in RX:
        src = text if ftype in ('email', 'account_number') else digit_fix(text)
        if rx.search(src):
            return ftype
    return None


def to_lines(regions):
    if not regions:
        return []
    rs = sorted(regions, key=lambda r: (r['bbox'][1] + r['bbox'][3]) / 2)
    med = np.median([r['bbox'][3] - r['bbox'][1] for r in rs]) or 10
    lines = [[rs[0]]]
    for r in rs[1:]:
        cy = (r['bbox'][1] + r['bbox'][3]) / 2
        ly = np.mean([(q['bbox'][1] + q['bbox'][3]) / 2 for q in lines[-1]])
        if abs(cy - ly) <= 0.5 * med:
            lines[-1].append(r)
        else:
            lines.append([r])
    return [sorted(l, key=lambda r: r['bbox'][0]) for l in lines]


def box_coverage(target, boxes):
    """Share of `target` covered by the union of `boxes`."""
    x0, y0, x1, y1 = [int(v) for v in target]
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return 0.0
    m = np.zeros((h, w), bool)
    for b in boxes:
        a0, b0 = max(int(b[0]), x0) - x0, max(int(b[1]), y0) - y0
        a1, b1 = min(int(b[2]), x1) - x0, min(int(b[3]), y1) - y0
        if a1 > a0 and b1 > b0:
            m[b0:b1, a0:a1] = True
    return float(m.mean())


def _keyword_preds(lines):
    preds = []
    for li, line in enumerate(lines):
        for ri, r in enumerate(line):
            m = match_label(r['text'])
            if not m:
                continue
            ftype, lab = m
            vals, vline = [], li
            sv = split_value(r, lab)
            if sv:
                vals.append(sv[0])
            for q in line[ri + 1:]:
                if match_label(q['text']):
                    break
                if re.search(r'[A-Za-z0-9]', q['text']):
                    vals.append(q['bbox'])
            if not vals and li + 1 < len(lines):
                nxt = [q for q in lines[li + 1]
                       if r['bbox'][0] - 20 <= q['bbox'][0] <= r['bbox'][2] + 40 and not match_label(q['text'])]
                vals += [q['bbox'] for q in nxt]
                vline = li + 1
            if ftype == 'address' and vals:
                x0 = min(v[0] for v in vals)
                for nl in lines[vline + 1: vline + 3]:
                    if any(match_label(q['text']) for q in nl):
                        break
                    cont = [q['bbox'] for q in nl if q['bbox'][0] >= x0 - 40]
                    if not cont:
                        break
                    vals += cont
            preds += [{'type': ftype, 'bbox': list(v), 'source': 'keyword'} for v in vals]
    return preds


def _date_context_preds(lines, preds):
    out = []
    for li, line in enumerate(lines):
        for ri, r in enumerate(line):
            if regex_type(r['text']) != 'date':
                continue
            if box_coverage(r['bbox'], [p['bbox'] for p in preds + out]) >= 0.5:
                continue
            context = [q['text'] for q in line[:ri]]
            if not context and li > 0:
                context = [q['text'] for q in lines[li - 1] if abs(q['bbox'][0] - r['bbox'][0]) < 60]
            hint = next((h for h in map(date_hint, context) if h), None)
            if hint:
                out.append({'type': hint, 'bbox': list(r['bbox']), 'source': 'date_context'})
    return out


def detect(regions):
    """Suggest sensitive-field boxes from OCR regions (hybrid, OCR-tolerant)."""
    lines = to_lines(regions)
    preds = _keyword_preds(lines)
    preds += _date_context_preds(lines, preds)
    for r in regions:
        m = match_label(r['text'])
        if m:
            sv = split_value(r, m[1])
            if not sv:
                continue
            box, text = sv
        else:
            box, text = r['bbox'], r['text']
        ftype = regex_type(text)
        if ftype is None or ftype == 'date':      # bare dates need a label (avoids e.g. application dates)
            continue
        if box_coverage(box, [p['bbox'] for p in preds]) >= 0.5:
            continue
        preds.append({'type': ftype, 'bbox': list(box), 'source': 'regex'})
    return preds
