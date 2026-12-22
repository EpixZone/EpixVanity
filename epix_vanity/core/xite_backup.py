"""Encrypted, single-line backups for an isolated Xite publisher."""

import base64
import re
import secrets

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from .xite import XiteKeyPair

BACKUP_PREFIX = "epix-xite-v1:"
INDEXED_PREFIX = "epix-xite-v2:"
MAX_PASSWORD_BYTES = 1024

# Both versions authenticate the complete ASCII header. After the 16-byte
# salt and 12-byte nonce, v1 encrypts two 32-byte secrets and v2 encrypts
# a 32-byte seed and 4-byte index. The last 16 bytes are the GCM tag.
_SALT_SIZE = 16
_NONCE_SIZE = 12
_HEADER_SIZE = len(BACKUP_PREFIX) + 63 + 1
BACKUP_LENGTH = _HEADER_SIZE + 144  # v1, also the maximum input length
INDEXED_LENGTH = _HEADER_SIZE + 108
_ADDRESS = r"epix1[qpzry9x8gf2tvdw0s3jn54khce6mua7l]{58}"
_FORMATS = {
    BACKUP_LENGTH: re.compile(rf"{BACKUP_PREFIX}({_ADDRESS}):([A-Za-z0-9_-]{{144}})"),
    INDEXED_LENGTH: re.compile(rf"{INDEXED_PREFIX}({_ADDRESS}):([A-Za-z0-9_-]{{107}}=)"),
}
_OPEN_ERROR = "Invalid Xite backup or password"


def _cipher(password: str, salt: bytes) -> AESGCM:
    error = f"Password must contain 1 to {MAX_PASSWORD_BYTES} UTF-8 bytes"
    if not isinstance(password, str) or not 1 <= len(password) <= MAX_PASSWORD_BYTES:
        raise ValueError(error)
    try:
        encoded = password.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(error) from None
    if len(encoded) > MAX_PASSWORD_BYTES:
        raise ValueError(error)
    # The version fixes the cost. Input data cannot request more memory.
    kdf = Scrypt(salt=salt, length=32, n=2**17, r=8, p=1)
    return AESGCM(kdf.derive(encoded))


def seal_backup(pair: XiteKeyPair, password: str) -> str:
    """Encrypt the isolated seed and its index, or both secrets for v1."""
    address = pair.address
    if (
        len(pair.master_seed) != 32
        or len(pair.private_key) != 32
        or not re.fullmatch(_ADDRESS, address)
    ):
        raise ValueError("Invalid Xite key pair")
    if pair.address_index is None:
        prefix, owner = BACKUP_PREFIX, pair.private_key
    else:
        prefix, owner = INDEXED_PREFIX, pair.address_index.to_bytes(4, "big")
    header = f"{prefix}{address}:"
    salt = secrets.token_bytes(_SALT_SIZE)
    nonce = secrets.token_bytes(_NONCE_SIZE)
    ciphertext = _cipher(password, salt).encrypt(
        nonce, pair.master_seed + owner, header.encode("ascii")
    )
    return header + base64.urlsafe_b64encode(salt + nonce + ciphertext).decode("ascii")


def open_backup(blob: str, password: str) -> XiteKeyPair:
    """Authenticate the version, address and keys before returning a publisher."""
    if not isinstance(blob, str) or len(blob) not in _FORMATS:
        raise ValueError(_OPEN_ERROR)
    match = _FORMATS[len(blob)].fullmatch(blob)
    if not match:
        raise ValueError(_OPEN_ERROR)
    address, encoded = match.groups()
    body = base64.urlsafe_b64decode(encoded)
    if base64.urlsafe_b64encode(body).decode("ascii") != encoded:
        raise ValueError(_OPEN_ERROR)
    salt = body[:_SALT_SIZE]
    start = _SALT_SIZE + _NONCE_SIZE
    nonce = body[_SALT_SIZE:start]
    header = blob[:_HEADER_SIZE].encode("ascii")
    try:
        keys = _cipher(password, salt).decrypt(nonce, body[start:], header)
        if blob.startswith(INDEXED_PREFIX):
            pair = XiteKeyPair.from_seed(keys[:32], int.from_bytes(keys[32:], "big"))
        else:
            pair = XiteKeyPair(master_seed=keys[:32], private_key=keys[32:])
        if pair.address == address:
            return pair
    except (InvalidTag, ValueError):
        pass
    raise ValueError(_OPEN_ERROR)
