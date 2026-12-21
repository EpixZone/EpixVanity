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


@pytest.mark.parametrize(
    "index,account,address",
    [
        (
            0,
            "epix1axwat7np6kyqpadh5ju9kq0djw4m9e8wqry7wp",
            "epix1r6u4l24g4sj8uf70zjcf50jsdxcdx80gxsq0wzrq8jp2f6xafrfqjdqg2u",
        ),
        (
            42,
            "epix162gu2ht5ky5jg4uw75he6dprmqk32jd25u54jc",
            "epix14w3t4pff6nafjwyvf30cnevupryzzda0yqedx0ah6706msp78r7qawpe8k",
        ),
        (
            99_999_999,
            "epix1mpujlk5fety547h7lwp207nztcgkwxmr9wvlug",
            "epix1g22qt898chljt0g2nfc4dcdy6w57x05whlwk9zrwrtjyz6m5ajwq2a48lr",
        ),
    ],
)
def test_epixnet_indexed_recovery_vectors(index, account, address):
    # Computed with the Rust epix-crypt implementation at bea14712 using
    # hd_privatekey(&"02".repeat(32), index) and new_xite_address.
    pair = XiteKeyPair.from_seed(MASTER, index)
    assert pair.address_index == index
    assert pair.owner_account == account
    assert pair.address == address


@pytest.mark.parametrize("index", [-1, 100_000_000, 2**32, None, True, False, 1.0, "42"])
def test_recovery_index_is_not_coerced_or_wrapped(index):
    with pytest.raises(ValueError, match="address_index"):
        XiteKeyPair.from_seed(MASTER, index)


def test_generated_owner_does_not_share_the_auth_child(monkeypatch):
    from epix_vanity.core import xite

    # Model a rare collision without depending on the random choices made
    # inside the HD key library.
    indices = iter((42, 43))
    monkeypatch.setattr(xite, "_new_secret", lambda: MASTER)
    monkeypatch.setattr(xite.secrets, "randbelow", lambda limit: next(indices))
    monkeypatch.setattr(xite, "auth_index", lambda address: 42)
    pair = XiteKeyPair.generate()
    assert pair.address_index == 43
    assert pair == XiteKeyPair.from_seed(MASTER, 43)
