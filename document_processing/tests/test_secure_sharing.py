"""Secure sharing: the main security rules (subset of the 28 checks in Notebook 07)."""
import os
import pytest
from cryptography.exceptions import InvalidTag
from document_processing import secure_sharing as ss


class Clock:
    def __init__(self): self.t = 1_800_000_000.0
    def __call__(self): return self.t


@pytest.fixture
def svc(tmp_path):
    clock = Clock()
    return ss.ShareService(str(tmp_path), clock=clock), clock


def open_link(svc, link, otp=None):
    token, key = ss.split_link(link)
    cipher, info = svc.open_share(token, otp_code=otp)
    return ss.decrypt_in_browser(cipher, key, info['share_id'], info['doc_sha256'])


def test_valid_link_and_no_key_on_server(svc, tmp_path):
    s, _ = svc
    link, _, _ = s.create_share(b'protected copy', 'alice')
    assert open_link(s, link) == b'protected copy'
    token, key = ss.split_link(link)
    raw = open(os.path.join(tmp_path, 'safescan_shares.sqlite3'), 'rb').read()
    assert token.encode() not in raw and key.encode() not in raw


def test_expiry_revoke_and_view_limit(svc):
    s, clock = svc
    link, _, _ = s.create_share(b'x', 'alice', expires_in_s=60)
    clock.t += 61
    with pytest.raises(ss.ShareError, match='expired'):
        open_link(s, link)
    link, _, sid = s.create_share(b'x', 'alice')
    assert s.revoke(sid, 'alice')
    with pytest.raises(ss.ShareError, match='revoked'):
        open_link(s, link)
    link, _, _ = s.create_share(b'x', 'alice', max_views=2)
    open_link(s, link); open_link(s, link)
    with pytest.raises(ss.ShareError, match='limit_reached'):
        open_link(s, link)


def test_otp_and_tampering(svc, tmp_path):
    s, _ = svc
    link, code, sid = s.create_share(b'secret', 'alice', otp=True)
    with pytest.raises(ss.ShareError, match='otp_required'):
        open_link(s, link)
    assert open_link(s, link, code) == b'secret'
    link, _, sid = s.create_share(b'secret', 'alice')
    p = os.path.join(tmp_path, 'files', f'{sid}.bin')
    data = bytearray(open(p, 'rb').read()); data[-1] ^= 1; open(p, 'wb').write(bytes(data))
    with pytest.raises(InvalidTag):
        open_link(s, link)
