"""Interoperability with EpixNet's v2 publisher addresses."""

from dataclasses import FrozenInstanceError

import bech32
import pytest

pytest.importorskip("cryptography.hazmat.primitives.asymmetric.mldsa")
pytest.importorskip("embit.bip32")
from cryptography.hazmat.primitives.asymmetric import ec, mldsa

from epix_vanity.core.xite import XiteKeyPair, xite_address

MASTER = b"\x02" * 32
OWNER = b"\x01" * 32
COMPRESSED = bytes.fromhex("031b84c5567b126440995d3ed5aaba0565d71e1834604819ff9c17f5e9d5dd078f")


def test_epixnet_public_key_vector():
    # epix-crypt/src/xite_address.rs supplies the ML-DSA seed directly here.
    key = mldsa.MLDSA65PrivateKey.from_seed_bytes(b"\x03" * 32)
    address = xite_address(COMPRESSED, key.public_key().public_bytes_raw())
    assert address == "epix18c9p9yndy6yrnjweq98t7yv7629xvauesc08vg9uykh7eye4adzssg3m5n"
    assert bech32.bech32_decode(address) == (None, None)


def test_epixnet_dedicated_profile_vector():
    # Computed separately with EpixNet #887's privatekey_to_address and
    # new_xite_address(&"02".repeat(32), &"01".repeat(32)), including HKDF.
    pair = XiteKeyPair(master_seed=MASTER, private_key=OWNER)
    assert pair.master_address == "epix12pg2fa9nlyeccdrjmnqp4p78dg2yk0yurd2n53"
    assert pair.owner_account == "epix1rfjz7r3u8t65teavh5utquj3kwvsj983khd50t"
    assert pair.secp256k1 == COMPRESSED
    assert len(pair.ml_dsa_65) == 1952
    assert pair.address == "epix1lhtsvugc3lhxyrm5fp7pdks6jy4ul6hl6p2g7g4x385q2wgpmfasjvvqcm"
    assert pair.address == xite_address(pair.secp256k1, pair.ml_dsa_65)


def test_publisher_is_bound_to_profile_and_owner():
    original = XiteKeyPair(MASTER, OWNER)
    other_profile = XiteKeyPair(b"\x03" * 32, OWNER)
    other_owner = XiteKeyPair(MASTER, b"\x04" * 32)
    assert original.owner_account == other_profile.owner_account
    assert original.master_address == other_owner.master_address
    for other in (other_profile, other_owner):
        assert other.ml_dsa_65 != original.ml_dsa_65
        assert other.address != original.address
    assert xite_address(other_owner.secp256k1, original.ml_dsa_65) != original.address


def test_new_profiles_use_independent_keys_and_can_be_reconstructed():
    first = XiteKeyPair.generate()
    second = XiteKeyPair.generate()
    assert len({first.master_seed, first.private_key, second.master_seed, second.private_key}) == 4
    assert first.address != second.address
    assert first.address == XiteKeyPair(first.master_seed, first.private_key).address
    assert len(first.address) == 63
    assert first.address.startswith("epix1")
    assert first.address.islower()


def test_pair_is_immutable_and_redacted():
    pair = XiteKeyPair(MASTER, OWNER)
    assert repr(pair) == "XiteKeyPair(master_seed=<redacted>, private_key=<redacted>)"
    with pytest.raises(FrozenInstanceError):
        pair.private_key = MASTER
    with pytest.raises(FrozenInstanceError):
        pair.address = pair.owner_account


@pytest.mark.parametrize(
    "invalid",
    [
        bytes(31),
        bytes(33),
        bytes(32),
        ec.SECP256K1().group_order.to_bytes(32, "big"),
        b"\xff" * 32,
        bytearray(OWNER),
        "1" * 32,
        None,
    ],
)
def test_invalid_profile_or_owner_material_is_rejected(invalid):
    with pytest.raises(ValueError, match="master_seed"):
        XiteKeyPair(invalid, OWNER)
    with pytest.raises(ValueError, match="private_key"):
        XiteKeyPair(MASTER, invalid)


@pytest.mark.parametrize(
    "invalid",
    [
        COMPRESSED[:-1],
        b"\x04" + bytes(64),
        b"\x04" + bytes(32),
        b"\x02" + b"\xff" * 32,
        bytearray(COMPRESSED),
    ],
)
def test_public_key_requires_valid_compressed_secp256k1(invalid):
    with pytest.raises(ValueError):
        xite_address(invalid, bytes(1952))


@pytest.mark.parametrize("invalid", [bytes(1951), bytes(1953), "x" * 1952, bytearray(1952)])
def test_public_key_requires_exact_ml_dsa_65_encoding(invalid):
    with pytest.raises(ValueError, match="ML-DSA-65"):
        xite_address(COMPRESSED, invalid)
