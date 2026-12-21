"""Portable Xite backup interoperability, authentication and input limits."""

import base64
import secrets

import pytest

pytest.importorskip("cryptography.hazmat.primitives.asymmetric.mldsa")
pytest.importorskip("embit.bip32")
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from epix_vanity.core import xite_backup
from epix_vanity.core.xite import XiteKeyPair
from epix_vanity.core.xite_backup import open_backup, seal_backup

PASSWORD = "  tęst 🔑 backup passphrase  "
INVALID = "^Invalid Xite backup or password$"


@pytest.fixture(scope="module")
def pair():
    return XiteKeyPair(master_seed=bytes(range(32)), private_key=bytes(range(32, 64)))


@pytest.fixture(scope="module")
def backup(pair):
    return seal_backup(pair, PASSWORD)


def test_pasteable_and_round_trips_exact_keys(pair, backup):
    assert len(backup) == xite_backup.BACKUP_LENGTH == 221
    assert backup.isascii() and not any(c.isspace() for c in backup)
    assert backup.startswith(f"epix-xite-v1:{pair.address}:")
    assert pair.private_key.hex() not in backup
    assert pair.master_seed.hex() not in backup
    recovered = open_backup(backup, PASSWORD)
    assert recovered.address == pair.address
    assert recovered.private_key == pair.private_key
    assert recovered.master_seed == pair.master_seed


def test_each_seal_uses_a_fresh_salt_and_nonce(pair, backup):
    def parts(line):
        raw = base64.urlsafe_b64decode(line.rsplit(":", 1)[1])
        assert len(raw) == 108
        return raw[:16], raw[16:28]

    salt, nonce = parts(backup)
    other_salt, other_nonce = parts(seal_backup(pair, PASSWORD))
    assert other_salt != salt
    assert other_nonce != nonce


def test_v1_layout_and_authentication_of_the_exact_header(pair, backup):
    header, encoded = backup.rsplit(":", 1)
    body = base64.urlsafe_b64decode(encoded)
    kdf = Scrypt(salt=body[:16], length=32, n=131072, r=8, p=1)
    cipher = AESGCM(kdf.derive(PASSWORD.encode("utf-8")))
    keys = cipher.decrypt(body[16:28], body[28:], (header + ":").encode("ascii"))
    assert keys == pair.master_seed + pair.private_key


def test_even_authenticated_keys_must_match_the_address(pair):
    other = XiteKeyPair(master_seed=bytes(range(1, 33)), private_key=pair.private_key)
    header = f"epix-xite-v1:{other.address}:"
    salt = secrets.token_bytes(16)
    nonce = secrets.token_bytes(12)
    kdf = Scrypt(salt=salt, length=32, n=131072, r=8, p=1)
    cipher = AESGCM(kdf.derive(PASSWORD.encode("utf-8")))
    ciphertext = cipher.encrypt(nonce, pair.master_seed + pair.private_key, header.encode("ascii"))
    blob = header + base64.urlsafe_b64encode(salt + nonce + ciphertext).decode("ascii")
    with pytest.raises(ValueError, match=INVALID):
        open_backup(blob, PASSWORD)


@pytest.mark.parametrize("offset", [0, 16, 28, -1])
def test_rejects_damage_to_salt_nonce_ciphertext_or_tag(backup, offset):
    header, encoded = backup.rsplit(":", 1)
    raw = bytearray(base64.urlsafe_b64decode(encoded))
    raw[offset] ^= 1
    damaged = header + ":" + base64.urlsafe_b64encode(raw).decode("ascii")
    with pytest.raises(ValueError, match=INVALID):
        open_backup(damaged, PASSWORD)


def test_password_is_exact_and_never_logged(backup, capsys, caplog):
    with pytest.raises(ValueError, match=INVALID):
        open_backup(backup, PASSWORD.strip())
    assert capsys.readouterr() == ("", "")
    assert not caplog.records


def test_bad_format_or_password_size_is_rejected_before_the_kdf(pair, backup, monkeypatch):
    def unexpected_kdf(**kwargs):
        pytest.fail("Invalid input reached scrypt")

    monkeypatch.setattr(xite_backup, "Scrypt", unexpected_kdf)
    for malformed in [
        "",
        backup + "\n",
        backup[:-1],
        backup + "Z" * 1_000_000,
        backup.replace("v1:", "v2:", 1),
        backup.replace("epix1", "Epix1", 1),
        backup[:-1] + "=",
        backup[:-1] + "+",
        backup[:-1] + "ß",
    ]:
        with pytest.raises(ValueError, match=INVALID):
            open_backup(malformed, PASSWORD)
    for invalid in ["", "x" * 1025, "é" * 513, "\ud800"]:
        with pytest.raises(ValueError, match=INVALID):
            open_backup(backup, invalid)
        with pytest.raises(ValueError, match="Password must"):
            seal_backup(pair, invalid)


@pytest.fixture(scope="module")
def indexed():
    pair = XiteKeyPair.from_seed(bytes(range(32)), 0)
    return pair, seal_backup(pair, PASSWORD)


def test_indexed_backup_encrypts_seed_and_exact_index(indexed):
    pair, line = indexed
    assert len(line) == xite_backup.INDEXED_LENGTH == 185
    header, encoded = line.rsplit(":", 1)
    assert header == f"epix-xite-v2:{pair.address}"
    body = base64.urlsafe_b64decode(encoded)
    assert len(body) == 80
    kdf = Scrypt(salt=body[:16], length=32, n=131072, r=8, p=1)
    cipher = AESGCM(kdf.derive(PASSWORD.encode("utf-8")))
    plaintext = cipher.decrypt(body[16:28], body[28:], (header + ":").encode("ascii"))
    assert plaintext == pair.master_seed + bytes(4)
    assert open_backup(line, PASSWORD) == pair
    assert pair.master_seed.hex() not in line and pair.private_key.hex() not in line


def test_indexed_backup_rejects_tampering_and_noncanonical_base64(indexed):
    pair, line = indexed
    header, encoded = line.rsplit(":", 1)
    damaged = bytearray(base64.urlsafe_b64decode(encoded))
    damaged[-1] ^= 1
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    # Flip one unused padding bit. A permissive decoder yields the same body.
    alternate = line[:-2] + alphabet[alphabet.index(line[-2]) ^ 1] + "="
    other = XiteKeyPair.from_seed(pair.master_seed, 1)
    for bad in (
        alternate,
        line.replace("v2:", "v1:", 1),
        line.replace(pair.address, other.address),
        header + ":" + base64.urlsafe_b64encode(damaged).decode("ascii"),
    ):
        with pytest.raises(ValueError, match=INVALID):
            open_backup(bad, PASSWORD)
    with pytest.raises(ValueError, match=INVALID):
        open_backup(line, "wrong passphrase")


def test_indexed_backup_checks_decrypted_index_and_address(indexed):
    pair, line = indexed
    header = (line.rsplit(":", 1)[0] + ":").encode("ascii")
    salt = secrets.token_bytes(16)
    kdf = Scrypt(salt=salt, length=32, n=131072, r=8, p=1)
    cipher = AESGCM(kdf.derive(PASSWORD.encode("utf-8")))
    for index in (1, 100_000_000):
        nonce = secrets.token_bytes(12)
        payload = pair.master_seed + index.to_bytes(4, "big")
        ciphertext = cipher.encrypt(nonce, payload, header)
        blob = header + base64.urlsafe_b64encode(salt + nonce + ciphertext)
        with pytest.raises(ValueError, match=INVALID):
            open_backup(blob.decode("ascii"), PASSWORD)
