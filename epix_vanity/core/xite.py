"""Native EpixNet Xite addresses and isolated publishing profiles."""

import hashlib
import secrets
from dataclasses import dataclass, field
from typing import Optional

import bech32
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, mldsa
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from embit.bip32 import HDKey

from .crypto import EpixCrypto

_CURVE = ec.SECP256K1()
_SEED_DOMAIN = b"EpixNet/Xite/ML-DSA-65/publisher-seed/v2"
_ADDRESS_DOMAIN = b"EpixNet/Xite/secp256k1+ML-DSA-65/v2\0"
_BECH32M = 0x2BC830A3  # BIP 350
_INDEX_LIMIT = 100_000_000


def _check_bytes(value: bytes, size: int, name: str) -> None:
    if not isinstance(value, bytes) or len(value) != size:
        raise ValueError(f"{name} must be {size} bytes")


def xite_address(secp256k1: bytes, ml_dsa_65: bytes) -> str:
    """Commit to a compressed SEC1 key and a raw ML-DSA-65 verification key."""
    _check_bytes(secp256k1, 33, "Compressed secp256k1 public key")
    _check_bytes(ml_dsa_65, 1952, "ML-DSA-65 public key")
    ec.EllipticCurvePublicKey.from_encoded_point(_CURVE, secp256k1)
    digest = hashlib.sha256(_ADDRESS_DOMAIN + secp256k1 + ml_dsa_65).digest()
    words = bech32.convertbits(digest, 8, 5)
    if words is None:
        raise ValueError("Failed to encode Xite commitment")

    # The account encoder uses classic Bech32. Reuse its polynomial with
    # the Bech32m constant for this fixed-width, 32-byte commitment.
    values = bech32.bech32_hrp_expand("epix") + words + [0] * 6
    checksum = bech32.bech32_polymod(values) ^ _BECH32M
    words.extend((checksum >> shift) & 31 for shift in range(25, -1, -5))
    return "epix1" + "".join(bech32.CHARSET[word] for word in words)


def _public_key(secret: bytes, name: str) -> ec.EllipticCurvePublicKey:
    _check_bytes(secret, 32, name)
    scalar = int.from_bytes(secret, "big")
    if not 0 < scalar < _CURVE.group_order:
        raise ValueError(f"Invalid secp256k1 scalar for {name}")
    return ec.derive_private_key(scalar, _CURVE).public_key()


def _account(key: ec.EllipticCurvePublicKey) -> str:
    # EpixNet always uses the epix HRP, regardless of CLI chain settings.
    crypto = EpixCrypto()
    encoded = key.public_bytes(
        serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint
    )
    return crypto.eth_address_to_bech32(crypto.public_key_to_eth_address(encoded))


def account_address(private_key: bytes) -> str:
    """Return the conventional Epix account address for a private key."""
    return _account(_public_key(private_key, "account key"))


def auth_index(address: str) -> int:
    """EpixNet's per-Xite authentication child, separate from ownership."""
    return int.from_bytes(address.encode("ascii"), "big") % _INDEX_LIMIT


def _new_secret() -> bytes:
    return (1 + secrets.randbelow(_CURVE.group_order - 1)).to_bytes(32, "big")


@dataclass(frozen=True, repr=False)
class XiteKeyPair:
    """An isolated publisher, optionally recoverable via a signed HD index.

    Direct construction represents an existing non-indexed v1 backup.
    Use from_seed or generate for new, indexed EpixNet publishers.
    """

    master_seed: bytes = field(repr=False)
    private_key: bytes = field(repr=False)
    address_index: Optional[int] = field(default=None, init=False)
    master_address: str = field(init=False, compare=False)
    owner_account: str = field(init=False, compare=False)
    secp256k1: bytes = field(init=False, compare=False)
    ml_dsa_65: bytes = field(init=False, compare=False)
    address: str = field(init=False, compare=False)

    def __repr__(self) -> str:
        return "XiteKeyPair(master_seed=<redacted>, private_key=<redacted>)"

    @classmethod
    def generate(cls) -> "XiteKeyPair":
        """Create fresh keys without accessing an existing EpixNet profile."""
        while True:
            index = secrets.randbelow(_INDEX_LIMIT)
            pair = cls.from_seed(_new_secret(), index)
            # The local auth key also uses a direct BIP32 child. Never
            # assign it the owner's authority, even on an index collision.
            if index != auth_index(pair.address):
                return pair

    @classmethod
    def from_seed(cls, master_seed: bytes, address_index: int) -> "XiteKeyPair":
        """Reproduce epix_user::User::new_xite_data at a signed index."""
        _check_bytes(master_seed, 32, "master_seed")
        if type(address_index) is not int or not 0 <= address_index < _INDEX_LIMIT:
            raise ValueError("Invalid EpixNet address_index")
        owner = HDKey.from_seed(master_seed).child(address_index).secret
        pair = cls(master_seed=master_seed, private_key=owner)
        object.__setattr__(pair, "address_index", address_index)
        return pair

    def __post_init__(self) -> None:
        master = _public_key(self.master_seed, "master_seed")
        owner = _public_key(self.private_key, "private_key")
        account = _account(owner)
        compressed = owner.public_bytes(
            serialization.Encoding.X962, serialization.PublicFormat.CompressedPoint
        )
        # EpixNet binds the signing seed to the classical owner account.
        # The native address only exists after both public keys are known.
        seed = HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=_SEED_DOMAIN,
            info=account.encode("ascii"),
        ).derive(self.master_seed)
        signer = mldsa.MLDSA65PrivateKey.from_seed_bytes(seed)
        verification_key = signer.public_key().public_bytes_raw()
        object.__setattr__(self, "master_address", _account(master))
        object.__setattr__(self, "owner_account", account)
        object.__setattr__(self, "secp256k1", compressed)
        object.__setattr__(self, "ml_dsa_65", verification_key)
        object.__setattr__(self, "address", xite_address(compressed, verification_key))
