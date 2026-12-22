"""Install a dedicated publishing identity into a new EpixNet data folder."""

import base64
import json
import os
from pathlib import Path
import shutil
import subprocess

from embit.bip32 import HDKey

from .crypto import EpixCrypto
from .xite import XiteKeyPair, account_address, auth_index


def _user_record(pair: XiteKeyPair) -> dict:
    # Match epix_user::User::xite_data. This auth key is distinct from the
    # signing key and is never used to sign the public manifest.
    index = auth_index(pair.address)
    if pair.address_index == index:
        raise ValueError("The Xite owner and authentication keys must be distinct")
    auth = HDKey.from_seed(pair.master_seed).child(index).secret
    crypto = EpixCrypto()
    return {
        pair.master_address: {
            "schema_version": 2,
            "master_seed": pair.master_seed.hex(),
            "xites": {
                pair.address: {
                    "auth_address": account_address(auth),
                    "auth_privatekey": crypto.private_key_to_wif(auth, compressed=False),
                    "privatekey": crypto.private_key_to_wif(pair.private_key, compressed=False),
                }
            },
        }
    }


def check_private_path(path: Path) -> None:
    """Reject destinations in a published tree, including through symlinks."""
    parent = path.parent.resolve(strict=True)
    for folder in (parent, *parent.parents):
        if (folder / "content.json").exists() or (
            folder.parent.name == "data" and folder.name.startswith("epix1")
        ):
            raise ValueError("Choose a private location outside the Xite tree")


def write_private(path: Path, data: str) -> None:
    """Exclusively create a private file without a world-readable window."""
    check_private_path(path)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
        stream.write(data.encode("ascii"))
        stream.flush()
        os.fsync(stream.fileno())


def _check_signed_root(path: Path, pair: XiteKeyPair) -> None:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "v": 2,
        "secp256k1": base64.b64encode(pair.secp256k1).decode("ascii"),
        "ml_dsa_65": base64.b64encode(pair.ml_dsa_65).decode("ascii"),
    }
    if pair.address_index is None:
        valid_index = "address_index" not in manifest
    else:
        index = manifest.get("address_index")
        valid_index = type(index) is int and index == pair.address_index
    if (
        not valid_index
        or manifest.get("address") != pair.address
        or manifest.get("inner_path") != "content.json"
        or manifest.get("epix_publisher") != expected
        or not manifest.get("signs", {}).get(pair.address, "").startswith("hybrid-v1:")
    ):
        raise ValueError("EpixNet did not confirm both expected publisher keys")


def initialize_profile(pair: XiteKeyPair, directory: Path, server: Path) -> Path:
    """Sign a fresh starter with EpixNet itself. Never merge into a live profile."""
    executable = server.resolve(strict=True)
    directory = directory.absolute()
    check_private_path(directory)
    directory.mkdir(mode=0o700, exist_ok=False)
    try:
        private = directory / "private"
        private.mkdir(mode=0o700)
        write_private(private / "users.json", json.dumps(_user_record(pair)))
        registry = {pair.address: {"own": True, "serving": False}}
        write_private(private / "xites.json", json.dumps(registry))

        site = directory / "data" / pair.address
        site.mkdir(mode=0o700, parents=True)
        draft = {"address": pair.address, "title": "My new Xite", "files": {}}
        # EpixNet covers the recovery index with both owner signatures.
        # Existing v1 backups have independent keys and no derivation index.
        if pair.address_index is not None:
            draft["address_index"] = pair.address_index
        root = site / "content.json"
        root.write_text(json.dumps(draft), encoding="utf-8")
        (site / "index.html").write_text(
            "<!doctype html><title>My new Xite</title><h1>My new Xite</h1>\n",
            encoding="utf-8",
        )
        for action in ("siteSign", "siteVerify"):
            subprocess.run(
                [str(executable), "--data-dir", str(directory), action, pair.address],
                cwd=directory,
                env={**os.environ, "EPIX_DATA_DIR": str(directory)},
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=120,
                check=True,
            )
        _check_signed_root(root, pair)
        return site
    except BaseException:
        # Only the directory exclusively created above belongs to this call.
        shutil.rmtree(directory)
        raise
