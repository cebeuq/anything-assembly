"""Ed25519 signatures, canonical JSON and hashing for aasm claims and packs.

Everything here is Python standard library only. The Ed25519 code follows
RFC 8032 section 5.1 (PureEdDSA over edwards25519 with SHA-512).

A *signed document* is a JSON object with one extra top-level key, ``signature``.
The signature covers every other key: the signed message is a fixed domain prefix
followed by the canonical JSON of the document with ``signature`` removed. Claims
(``aasm-claim/1``) and pack manifests (``aasm-pack/1``) are both signed documents,
so one verifier handles both.

Note: big-integer arithmetic in Python is not constant time. Keep signing keys on
the trusted referee host; do not sign attacker-chosen messages on a shared machine
where timing can be observed.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

__all__ = [
    "CLAIM_SCHEMA",
    "CLAIM_SIGNED_FIELDS",
    "KeyPair",
    "canonical_json_bytes",
    "default_signing_key_path",
    "ed25519_public_key",
    "ed25519_sign",
    "ed25519_verify",
    "explain_verification",
    "generate_keypair",
    "hash_canonical",
    "key_id_for",
    "load_keypair",
    "load_or_create_keypair",
    "save_keypair",
    "sha256_file",
    "sha256_hex",
    "sign_claim",
    "sign_document",
    "verify_claim",
    "verify_document",
]

# --------------------------------------------------------------------------------------
# Canonical JSON and SHA-256
# --------------------------------------------------------------------------------------


def _check_canonical(obj: Any, path: str = "$") -> None:
    if obj is None or isinstance(obj, (bool, str, int)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"canonical JSON forbids non-finite number at {path}")
        return
    if isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _check_canonical(item, f"{path}[{i}]")
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            if not isinstance(key, str):
                raise TypeError(f"canonical JSON requires string keys at {path} (got {type(key).__name__})")
            _check_canonical(value, f"{path}.{key}")
        return
    raise TypeError(f"canonical JSON cannot encode {type(obj).__name__} at {path}")


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize ``obj`` to deterministic UTF-8 JSON.

    Rules: object keys sorted by Unicode code point, no insignificant whitespace,
    integers in decimal, floats in shortest round-trip form, NaN and infinities
    rejected, only JSON-native types accepted (tuples become arrays). The same
    value always yields the same bytes on every machine.
    """
    _check_canonical(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256_hex(data: bytes | bytearray | memoryview) -> str:
    return hashlib.sha256(bytes(data)).hexdigest()


def sha256_file(path: str | os.PathLike[str], chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def hash_canonical(obj: Any) -> str:
    """SHA-256 (hex) of the canonical JSON of ``obj``."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


# --------------------------------------------------------------------------------------
# Ed25519 (RFC 8032)
# --------------------------------------------------------------------------------------

_P = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_SQRT_M1 = pow(2, (_P - 1) // 4, _P)

# Points are extended homogeneous coordinates (X, Y, Z, T) with x = X/Z, y = Y/Z, x*y = T/Z.
_Point = tuple[int, int, int, int]
_IDENTITY: _Point = (0, 1, 1, 0)


def _point_add(p: _Point, q: _Point) -> _Point:
    a = (p[1] - p[0]) * (q[1] - q[0]) % _P
    b = (p[1] + p[0]) * (q[1] + q[0]) % _P
    c = 2 * p[3] * q[3] * _D % _P
    d = 2 * p[2] * q[2] % _P
    e, f, g, h = b - a, d - c, d + c, b + a
    return (e * f % _P, g * h % _P, f * g % _P, e * h % _P)


def _point_double(p: _Point) -> _Point:
    a = p[0] * p[0] % _P
    b = p[1] * p[1] % _P
    c = 2 * p[2] * p[2] % _P
    h = a + b
    e = h - (p[0] + p[1]) ** 2 % _P
    g = a - b
    f = c + g
    return (e * f % _P, g * h % _P, f * g % _P, e * h % _P)


def _point_equal(p: _Point, q: _Point) -> bool:
    if (p[0] * q[2] - q[0] * p[2]) % _P != 0:
        return False
    return (p[1] * q[2] - q[1] * p[2]) % _P == 0


def _scalar_mult(s: int, p: _Point) -> _Point:
    q = _IDENTITY
    while s > 0:
        if s & 1:
            q = _point_add(q, p)
        p = _point_double(p)
        s >>= 1
    return q


def _recover_x(y: int, sign: int) -> int | None:
    if y >= _P:
        return None
    x2 = (y * y - 1) * pow(_D * y * y + 1, _P - 2, _P) % _P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = x * _SQRT_M1 % _P
    if (x * x - x2) % _P != 0:
        return None
    if (x & 1) != sign:
        x = _P - x
    return x


_BASE_Y = 4 * pow(5, _P - 2, _P) % _P
_BASE_X = _recover_x(_BASE_Y, 0)
assert _BASE_X is not None
_BASE: _Point = (_BASE_X, _BASE_Y, 1, _BASE_X * _BASE_Y % _P)

# _BASE_POW2[i] = 2**i * B, so a base-point multiply needs additions only.
_BASE_POW2: list[_Point] = []


def _base_mult(s: int) -> _Point:
    if not _BASE_POW2:
        p = _BASE
        for _ in range(256):
            _BASE_POW2.append(p)
            p = _point_double(p)
    q = _IDENTITY
    i = 0
    while s > 0:
        if s & 1:
            q = _point_add(q, _BASE_POW2[i])
        s >>= 1
        i += 1
    return q


def _compress(p: _Point) -> bytes:
    zinv = pow(p[2], _P - 2, _P)
    x = p[0] * zinv % _P
    y = p[1] * zinv % _P
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


def _decompress(data: bytes) -> _Point | None:
    if len(data) != 32:
        return None
    y = int.from_bytes(data, "little")
    sign = y >> 255
    y &= (1 << 255) - 1
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, x * y % _P)


def _is_small_order(p: _Point) -> bool:
    q = _point_double(_point_double(_point_double(p)))
    return _point_equal(q, _IDENTITY)


def _expand_secret(seed: bytes) -> tuple[int, bytes]:
    if len(seed) != 32:
        raise ValueError("Ed25519 private key must be 32 bytes")
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return a, h[32:]


def ed25519_public_key(private_key: bytes) -> bytes:
    """Derive the 32-byte public key from a 32-byte private key (seed)."""
    a, _ = _expand_secret(bytes(private_key))
    return _compress(_base_mult(a))


def ed25519_sign(private_key: bytes, message: bytes) -> bytes:
    """Return the 64-byte Ed25519 signature of ``message``."""
    seed = bytes(private_key)
    msg = bytes(message)
    a, prefix = _expand_secret(seed)
    pub = _compress(_base_mult(a))
    r = int.from_bytes(hashlib.sha512(prefix + msg).digest(), "little") % _L
    r_enc = _compress(_base_mult(r))
    k = int.from_bytes(hashlib.sha512(r_enc + pub + msg).digest(), "little") % _L
    s = (r + k * a) % _L
    return r_enc + s.to_bytes(32, "little")


def ed25519_verify(public_key: bytes, message: bytes, signature: bytes, *, strict: bool = True) -> bool:
    """Verify an Ed25519 signature. Never raises on malformed input; returns False.

    Checks the unbatched equation ``[S]B == R + [k]A`` and rejects non-canonical
    ``S`` (>= group order) and non-canonical point encodings. With ``strict`` (the
    default) small-order public keys and small-order ``R`` are rejected too, so a
    signature is bound to exactly one key and one message.
    """
    try:
        pub = bytes(public_key)
        sig = bytes(signature)
        msg = bytes(message)
    except (TypeError, ValueError):
        return False
    if len(pub) != 32 or len(sig) != 64:
        return False
    s = int.from_bytes(sig[32:], "little")
    if s >= _L:
        return False
    a_pt = _decompress(pub)
    r_pt = _decompress(sig[:32])
    if a_pt is None or r_pt is None:
        return False
    if strict and (_is_small_order(a_pt) or _is_small_order(r_pt)):
        return False
    k = int.from_bytes(hashlib.sha512(sig[:32] + pub + msg).digest(), "little") % _L
    left = _base_mult(s)
    right = _point_add(r_pt, _scalar_mult(k, a_pt))
    return _point_equal(left, right)


# --------------------------------------------------------------------------------------
# Key pairs on disk
# --------------------------------------------------------------------------------------

_KEY_FILE_SCHEMA = "aasm-signing-key/1"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX128_RE = re.compile(r"^[0-9a-f]{128}$")
SIGNING_KEY_ENV = "AASM_SIGNING_KEY"


def key_id_for(public_key: bytes | str) -> str:
    """Short stable identifier of a public key: first 16 hex chars of its SHA-256."""
    raw = bytes.fromhex(public_key) if isinstance(public_key, str) else bytes(public_key)
    return hashlib.sha256(raw).hexdigest()[:16]


@dataclass(frozen=True)
class KeyPair:
    private_key: bytes
    public_key: bytes

    def __post_init__(self) -> None:
        if len(self.private_key) != 32 or len(self.public_key) != 32:
            raise ValueError("Ed25519 keys must be 32 bytes each")

    @property
    def public_hex(self) -> str:
        return self.public_key.hex()

    @property
    def key_id(self) -> str:
        return key_id_for(self.public_key)

    def __repr__(self) -> str:  # never print the private key
        return f"KeyPair(key_id={self.key_id!r}, public_key={self.public_hex!r})"


def generate_keypair(seed: bytes | None = None) -> KeyPair:
    """Create a key pair from ``seed`` (32 bytes) or from the OS random source."""
    private = bytes(seed) if seed is not None else os.urandom(32)
    return KeyPair(private, ed25519_public_key(private))


def default_signing_key_path() -> Path:
    """Key file location: ``$AASM_SIGNING_KEY`` if it names a path, else ``~/.config/aasm/signing_key.json``."""
    env_val = os.environ.get(SIGNING_KEY_ENV, "").strip()
    if env_val and not _HEX64_RE.match(env_val.lower()):
        return Path(env_val).expanduser()
    return Path.home() / ".config" / "aasm" / "signing_key.json"


def _keypair_from_file(path: Path) -> KeyPair:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != _KEY_FILE_SCHEMA or doc.get("algorithm") != "ed25519":
        raise ValueError(f"{path} is not an {_KEY_FILE_SCHEMA} Ed25519 key file")
    private_hex = str(doc.get("private_key", ""))
    if not _HEX64_RE.match(private_hex):
        raise ValueError(f"{path} has a malformed private_key")
    kp = generate_keypair(bytes.fromhex(private_hex))
    stored_pub = doc.get("public_key")
    if stored_pub is not None and stored_pub != kp.public_hex:
        raise ValueError(f"{path} public_key does not match its private_key")
    return kp


def load_keypair(source: str | os.PathLike[str] | None = None) -> KeyPair:
    """Load a signing key.

    ``source`` may be a key file path or a 64-character hex seed. When omitted,
    ``$AASM_SIGNING_KEY`` is used (hex seed or path), then the default key file.
    Raises ``FileNotFoundError`` when no key exists.
    """
    if source is None:
        env_val = os.environ.get(SIGNING_KEY_ENV, "").strip()
        if env_val and _HEX64_RE.match(env_val.lower()):
            return generate_keypair(bytes.fromhex(env_val.lower()))
        path = default_signing_key_path()
    else:
        text = os.fspath(source)
        if _HEX64_RE.match(text.lower()):
            return generate_keypair(bytes.fromhex(text.lower()))
        path = Path(text).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"no aasm signing key at {path}")
    return _keypair_from_file(path)


def save_keypair(keypair: KeyPair, path: str | os.PathLike[str] | None = None, *, overwrite: bool = False) -> Path:
    """Write a key file readable only by its owner (mode 0600). Returns the path."""
    target = Path(path).expanduser() if path is not None else default_signing_key_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(target.parent, stat.S_IRWXU)
    except OSError:
        pass
    doc = {
        "schema": _KEY_FILE_SCHEMA,
        "algorithm": "ed25519",
        "private_key": keypair.private_key.hex(),
        "public_key": keypair.public_hex,
        "key_id": keypair.key_id,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    flags = os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if overwrite else os.O_EXCL)
    fd = os.open(target, flags, stat.S_IRUSR | stat.S_IWUSR)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, sort_keys=True)
        fh.write("\n")
    try:
        os.chmod(target, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    return target


def load_or_create_keypair(path: str | os.PathLike[str] | None = None) -> KeyPair:
    """Load the signing key, creating and saving a fresh one the first time."""
    try:
        return load_keypair(path)
    except FileNotFoundError:
        kp = generate_keypair()
        try:
            save_keypair(kp, path)
        except FileExistsError:  # another process created it first
            return load_keypair(path)
        return kp


# --------------------------------------------------------------------------------------
# Signed documents and claims
# --------------------------------------------------------------------------------------

CLAIM_SCHEMA = "aasm-claim/1"
SIGNED_DOMAIN = b"aasm-signed-document/1\n"

# Every aasm-claim/1 must carry these fields; all of them are covered by the signature.
CLAIM_SIGNED_FIELDS: tuple[str, ...] = (
    "contract_hash",
    "plan_hash",
    "image_hashes",
    "oracle_version",
    "policy_hash",
    "runner_hash",
    "referee_source_hash",
    "gpu_uuid",
    "driver",
    "mode",
    "stage_verdicts",
    "raw_evidence_hash",
)

_SIGNATURE_KEYS = frozenset({"algorithm", "public_key", "key_id", "signed_sha256", "sig"})


def _as_keypair(privkey: KeyPair | bytes | str) -> KeyPair:
    if isinstance(privkey, KeyPair):
        return privkey
    if isinstance(privkey, str):
        if not _HEX64_RE.match(privkey):
            raise ValueError("private key hex must be 64 lowercase hex characters")
        return generate_keypair(bytes.fromhex(privkey))
    return generate_keypair(bytes(privkey))


def _normalize_pubkeys(pubkey: Any) -> set[str] | None:
    """Return the set of acceptable public keys (lowercase hex), or None for 'embedded key'."""
    if pubkey is None:
        return None
    if isinstance(pubkey, KeyPair):
        return {pubkey.public_hex}
    if isinstance(pubkey, (bytes, bytearray, memoryview)):
        return {bytes(pubkey).hex()}
    if isinstance(pubkey, str):
        return {pubkey}
    if isinstance(pubkey, Iterable):
        out: set[str] = set()
        for item in pubkey:
            sub = _normalize_pubkeys(item)
            if sub:
                out |= sub
        return out
    raise TypeError(f"unsupported public key type: {type(pubkey).__name__}")


def _signed_message(payload: dict[str, Any]) -> tuple[bytes, str]:
    body = canonical_json_bytes(payload)
    return SIGNED_DOMAIN + body, hashlib.sha256(body).hexdigest()


def sign_document(payload: dict[str, Any], privkey: KeyPair | bytes | str) -> dict[str, Any]:
    """Return ``payload`` plus a ``signature`` block covering every other key."""
    if not isinstance(payload, dict):
        raise TypeError("signed documents must be JSON objects")
    body = {k: v for k, v in payload.items() if k != "signature"}
    kp = _as_keypair(privkey)
    message, digest = _signed_message(body)
    signed = dict(body)
    signed["signature"] = {
        "algorithm": "ed25519",
        "public_key": kp.public_hex,
        "key_id": kp.key_id,
        "signed_sha256": digest,
        "sig": ed25519_sign(kp.private_key, message).hex(),
    }
    return signed


def explain_verification(signed: Any, pubkey: Any = None) -> dict[str, Any]:
    """Verify a signed document and say why it failed.

    ``pubkey`` is the key (hex, bytes or :class:`KeyPair`) or collection of keys you
    trust. With ``pubkey=None`` the embedded key is used, which proves only that
    the document was not modified after signing, not who signed it.
    """

    def fail(reason: str) -> dict[str, Any]:
        return {"ok": False, "reason": reason, "key_id": None, "public_key": None}

    if not isinstance(signed, dict):
        return fail("not_an_object")
    block = signed.get("signature")
    if not isinstance(block, dict):
        return fail("missing_signature")
    if set(block.keys()) != _SIGNATURE_KEYS:
        return fail("malformed_signature_block")
    if block.get("algorithm") != "ed25519":
        return fail("unsupported_algorithm")
    pub_hex, sig_hex = block.get("public_key"), block.get("sig")
    if not isinstance(pub_hex, str) or not _HEX64_RE.match(pub_hex):
        return fail("malformed_public_key")
    if not isinstance(sig_hex, str) or not _HEX128_RE.match(sig_hex):
        return fail("malformed_signature")
    if block.get("key_id") != key_id_for(pub_hex):
        return fail("key_id_mismatch")
    try:
        trusted = _normalize_pubkeys(pubkey)
    except TypeError:
        return fail("malformed_trusted_key")
    if trusted is not None and pub_hex not in trusted:
        return fail("untrusted_public_key")
    body = {k: v for k, v in signed.items() if k != "signature"}
    try:
        message, digest = _signed_message(body)
    except (TypeError, ValueError):
        return fail("payload_not_canonical")
    if block.get("signed_sha256") != digest:
        return fail("payload_hash_mismatch")
    if body.get("schema") == CLAIM_SCHEMA:
        missing = [f for f in CLAIM_SIGNED_FIELDS if f not in body]
        if missing:
            return fail("claim_missing_fields:" + ",".join(missing))
    if not ed25519_verify(bytes.fromhex(pub_hex), message, bytes.fromhex(sig_hex)):
        return fail("signature_invalid")
    return {"ok": True, "reason": "verified", "key_id": block["key_id"], "public_key": pub_hex}


def verify_document(signed: Any, pubkey: Any = None) -> bool:
    return bool(explain_verification(signed, pubkey)["ok"])


def sign_claim(claim_payload: dict[str, Any], privkey: KeyPair | bytes | str) -> dict[str, Any]:
    """Sign an ``aasm-claim/1``. Raises ``ValueError`` if a mandatory signed field is absent."""
    payload = {k: v for k, v in dict(claim_payload).items() if k != "signature"}
    payload.setdefault("schema", CLAIM_SCHEMA)
    if payload["schema"] != CLAIM_SCHEMA:
        raise ValueError(f"sign_claim only signs {CLAIM_SCHEMA} documents (got {payload['schema']!r})")
    missing = [f for f in CLAIM_SIGNED_FIELDS if f not in payload]
    if missing:
        raise ValueError("claim payload missing signed fields: " + ", ".join(missing))
    return sign_document(payload, privkey)


def verify_claim(signed_claim: Any, pubkey: Any = None) -> bool:
    """True only if the signature covers the document exactly and matches ``pubkey``.

    Works for any signed document (claims and pack manifests). See
    :func:`explain_verification` for the meaning of ``pubkey=None``.
    """
    return verify_document(signed_claim, pubkey)
