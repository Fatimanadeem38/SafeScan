"""SafeScan - secure restricted sharing (prototype of the Django `secure_sharing` app).

Zero-knowledge design:
  * Every share gets its own random AES-256-GCM key.
  * The key is put ONLY in the link's #fragment (https://safescan.app/s/<token>#<key>).
    Browsers never send the fragment to the server, so the server never stores or sees the key.
  * The server stores: the encrypted file, a keyed hash of the token (never the token),
    a SHA-256 integrity hash, and access rules (expiry, views, OTP, download, status).
  * A full server breach (database + files) gives only ciphertext that cannot be decrypted.

In the real app, decrypt_in_browser() runs in the receiver's browser (WebCrypto API).
Here it runs in Python so the whole flow can be tested.
"""
import base64, hashlib, hmac, json, os, secrets, sqlite3, time
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAX_LIFETIME_S = 24 * 3600          # locked V1 rule: nothing kept longer than 24 hours
OTP_MAX_ATTEMPTS = 5


def b64u(b):
    return base64.urlsafe_b64encode(b).rstrip(b'=').decode()


def unb64u(s):
    return base64.urlsafe_b64decode(s + '=' * (-len(s) % 4))


def sha256_hex(b):
    return hashlib.sha256(b).hexdigest()


class ShareError(Exception):
    """Access refused. `.reason` is one of: invalid, expired, revoked, limit_reached,
    otp_required, otp_failed, otp_locked, missing."""
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class ShareService:
    def __init__(self, root, pepper=None, clock=time.time, base_url='https://safescan.app/s/'):
        os.makedirs(f'{root}/files', exist_ok=True)
        self.root, self.clock, self.base_url = root, clock, base_url
        # server-side secret for hashing tokens; in Django it comes from an environment variable
        self.pepper = pepper or secrets.token_bytes(32)
        self.db = sqlite3.connect(f'{root}/safescan_shares.sqlite3')
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS shares (
                share_id TEXT PRIMARY KEY, owner TEXT, token_hash TEXT UNIQUE,
                created REAL, expires REAL, max_views INTEGER, views INTEGER DEFAULT 0,
                one_time INTEGER, allow_download INTEGER, status TEXT,
                otp_hash TEXT, otp_salt TEXT, otp_attempts INTEGER DEFAULT 0,
                doc_sha256 TEXT, cipher_sha256 TEXT, purpose TEXT);
            CREATE TABLE IF NOT EXISTS access_log (
                ts REAL, share_id TEXT, outcome TEXT, ip_prefix TEXT, agent TEXT);''')

    # ---------- helpers ----------
    def _token_hash(self, token):
        return hmac.new(self.pepper, token.encode(), hashlib.sha256).hexdigest()

    @staticmethod
    def _otp_hash(code, salt):
        return hashlib.pbkdf2_hmac('sha256', code.encode(), salt, 200_000).hex()

    def _log(self, share_id, outcome, ip='', agent=''):
        parts = ip.split('.')
        ip_prefix = '.'.join(parts[:2]) + '.x.x' if len(parts) == 4 else ''   # never store the full IP
        self.db.execute('INSERT INTO access_log VALUES (?,?,?,?,?)',
                        (self.clock(), share_id, outcome, ip_prefix, agent[:40]))
        self.db.commit()

    def _path(self, share_id):
        return f'{self.root}/files/{share_id}.bin'

    # ---------- sender side ----------
    def create_share(self, doc_bytes, owner, purpose='', expires_in_s=MAX_LIFETIME_S, max_views=None,
                     one_time=False, otp=False, allow_download=False):
        """Encrypt and store a PROTECTED copy. Returns (link, otp_code_or_None, share_id).
        The original document must never be passed here, only the redacted/watermarked copy."""
        expires_in_s = min(int(expires_in_s), MAX_LIFETIME_S)
        share_id = b64u(secrets.token_bytes(9))            # internal id, never used for access
        token = secrets.token_urlsafe(32)                   # 256-bit access token (in the link path)
        key = AESGCM.generate_key(bit_length=256)           # per-share key (in the link fragment only)
        nonce = secrets.token_bytes(12)
        cipher = nonce + AESGCM(key).encrypt(nonce, doc_bytes, share_id.encode())   # AAD binds file to share
        with open(self._path(share_id), 'wb') as f:
            f.write(cipher)
        code, otp_hash, salt = None, None, None
        if otp:
            code = f'{secrets.randbelow(10 ** 6):06d}'      # would be emailed to the receiver
            salt = secrets.token_bytes(16)
            otp_hash = self._otp_hash(code, salt)
        now = self.clock()
        self.db.execute('''INSERT INTO shares (share_id, owner, token_hash, created, expires, max_views,
                           one_time, allow_download, status, otp_hash, otp_salt, doc_sha256, cipher_sha256, purpose)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                        (share_id, owner, self._token_hash(token), now, now + expires_in_s,
                         1 if one_time else max_views, int(one_time), int(allow_download), 'active',
                         otp_hash, salt.hex() if salt else None, sha256_hex(doc_bytes), sha256_hex(cipher), purpose))
        self.db.commit()
        return f'{self.base_url}{token}#{b64u(key)}', code, share_id

    def revoke(self, share_id, owner):
        cur = self.db.execute("UPDATE shares SET status='revoked' WHERE share_id=? AND owner=?", (share_id, owner))
        self.db.commit()
        self._delete_file(share_id)
        return cur.rowcount == 1

    def dashboard(self, owner):
        rows = self.db.execute('''SELECT share_id, purpose, status, views, max_views, expires FROM shares
                                  WHERE owner=? ORDER BY created DESC''', (owner,)).fetchall()
        return [dict(zip(['share_id', 'purpose', 'status', 'views', 'max_views', 'expires'], r)) for r in rows]

    # ---------- receiver side (server part) ----------
    def open_share(self, token, otp_code=None, ip='', agent=''):
        """Validate the request; return (ciphertext, info). Raises ShareError if access is refused.
        A view is counted only when everything passes and the file is actually sent."""
        row = self.db.execute('''SELECT share_id, expires, max_views, views, status, otp_hash, otp_salt,
                                 otp_attempts, allow_download, cipher_sha256, purpose, doc_sha256
                                 FROM shares WHERE token_hash=?''', (self._token_hash(token),)).fetchone()
        if row is None:
            self._log(None, 'invalid', ip, agent)
            raise ShareError('invalid')
        (sid, expires, max_views, views, status, otp_hash, otp_salt, attempts,
         allow_download, cipher_sha, purpose, doc_sha) = row
        reason = None
        if status == 'revoked':
            reason = 'revoked'
        elif self.clock() >= expires:
            reason = 'expired'
        elif max_views is not None and views >= max_views:
            reason = 'limit_reached'
        elif otp_hash:
            if attempts >= OTP_MAX_ATTEMPTS:
                reason = 'otp_locked'
            elif otp_code is None:
                reason = 'otp_required'
            elif not hmac.compare_digest(self._otp_hash(otp_code, bytes.fromhex(otp_salt)), otp_hash):
                self.db.execute('UPDATE shares SET otp_attempts=otp_attempts+1 WHERE share_id=?', (sid,))
                reason = 'otp_failed'
        if reason is None and not os.path.exists(self._path(sid)):
            reason = 'missing'
        if reason:
            self._log(sid, reason, ip, agent)
            raise ShareError(reason)
        with open(self._path(sid), 'rb') as f:
            cipher = f.read()
        self.db.execute('UPDATE shares SET views=views+1 WHERE share_id=?', (sid,))
        self._log(sid, 'success', ip, agent)
        return cipher, {'share_id': sid, 'allow_download': bool(allow_download), 'purpose': purpose,
                        'expires': expires, 'cipher_sha256': cipher_sha, 'doc_sha256': doc_sha}

    # ---------- housekeeping ----------
    def _delete_file(self, share_id):
        p = self._path(share_id)
        if os.path.exists(p):
            with open(p, 'r+b') as f:                       # overwrite before deleting
                f.write(secrets.token_bytes(os.path.getsize(p)))
            os.remove(p)

    def cleanup(self):
        """Delete files of expired or revoked shares (run every few minutes in production)."""
        rows = self.db.execute("SELECT share_id FROM shares WHERE expires<=? OR status='revoked'",
                               (self.clock(),)).fetchall()
        n = 0
        for (sid,) in rows:
            if os.path.exists(self._path(sid)):
                self._delete_file(sid); n += 1
            self.db.execute("UPDATE shares SET status=CASE WHEN status='revoked' THEN status ELSE 'expired' END "
                            "WHERE share_id=?", (sid,))
        self.db.commit()
        return n


# ---------- receiver side (browser part, simulated) ----------
def split_link(link):
    path, _, fragment = link.partition('#')
    return path.rsplit('/', 1)[-1], fragment


def decrypt_in_browser(cipher, key_fragment, share_id, expected_sha256=None):
    """What the receiver's browser does with WebCrypto. Raises cryptography.exceptions.InvalidTag
    if the key is wrong or the file was changed on the server."""
    key = unb64u(key_fragment)
    doc = AESGCM(key).decrypt(cipher[:12], cipher[12:], share_id.encode())
    if expected_sha256 and sha256_hex(doc) != expected_sha256:
        raise ValueError('integrity check failed')
    return doc
