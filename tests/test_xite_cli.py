"""Exercise Xite publishing and backup handling without a production profile."""

import base64
import json
import os
from pathlib import Path
import subprocess

import pytest

pytest.importorskip("cryptography.hazmat.primitives.asymmetric.mldsa")
pytest.importorskip("embit.bip32")
from click.testing import CliRunner

from epix_vanity.cli import cli
from epix_vanity.core.xite import XiteKeyPair
from epix_vanity.core.xite_backup import BACKUP_LENGTH, open_backup, seal_backup
from epix_vanity.core.xite_profile import initialize_profile

PASSWORD = "temporary test passphrase"
CONFIRM = f"{PASSWORD}\n{PASSWORD}\n"


@pytest.fixture
def pair(monkeypatch):
    keys = XiteKeyPair(bytes([2]) * 32, bytes([1]) * 32)
    monkeypatch.setattr(XiteKeyPair, "generate", lambda: keys)
    return keys


def invoke(args, answers=""):
    return CliRunner().invoke(cli, ["xite", *args], input=answers)


def assert_redacted(output, pair):
    for secret in [pair.master_seed.hex(), pair.private_key.hex(), PASSWORD]:
        assert secret not in output


def test_default_generation_creates_an_indexed_backup(tmp_path):
    path = tmp_path / "native.epixkey"
    # Match one arbitrary character so the real generator runs exactly once.
    result = invoke(
        ["generate", "^.", "--type", "regex", "--max-attempts", "1", "-o", str(path)], CONFIRM
    )
    assert result.exit_code == 0, result.output
    blob = path.read_text("ascii").strip()
    assert blob.startswith("epix-xite-v2:")
    pair = open_backup(blob, PASSWORD)
    assert type(pair.address_index) is int
    assert XiteKeyPair.from_seed(pair.master_seed, pair.address_index).address == pair.address
    assert pair.address in result.output
    assert blob not in result.output
    assert_redacted(result.output, pair)


def test_file_prefix_and_no_overwrite(pair, tmp_path):
    path = tmp_path / "publisher"
    args = ["generate", pair.address[5:9].upper(), "-o", str(path), "--max-attempts", "1"]
    result = invoke(args, CONFIRM)
    assert result.exit_code == 0, result.output
    assert pair.address in result.output
    assert_redacted(result.output, pair)
    blob = path.read_text("ascii").strip()
    assert blob not in result.output
    assert len(blob) == BACKUP_LENGTH
    assert open_backup(blob, PASSWORD) == pair
    if os.name == "posix":
        assert path.stat().st_mode & 0o077 == 0
    assert invoke(args).exit_code != 0
    assert path.read_text("ascii").strip() == blob


@pytest.mark.parametrize("kind", ["suffix", "contains", "regex"])
def test_portable_backup(pair, kind):
    fragment = pair.address[-3:]
    if kind == "regex":
        fragment += "$"
    result = invoke(
        ["generate", fragment, "--type", kind, "--max-attempts", "1", "--show-backup"], CONFIRM
    )
    assert result.exit_code == 0, result.output
    assert_redacted(result.output, pair)
    assert open_backup(result.output.splitlines()[-1], PASSWORD) == pair


@pytest.mark.parametrize(
    "args",
    [
        ["q"],
        ["q", "--show-backup", "-o", "file"],
        ["q", "--timeout", "nan", "--show-backup"],
        ["q", "--timeout", "-1", "--show-backup"],
        ["q", "--max-attempts", "0", "--show-backup"],
        ["b", "--show-backup"],
        ["q" * 59, "--show-backup"],
        ["q", "--gpu", "cuda", "--show-backup"],
    ],
)
def test_bad_options_precede_key_generation(args):
    result = invoke(["generate", *args])
    assert result.exit_code != 0
    assert "passphrase" not in result.output.lower()


def test_attempt_and_time_limits_do_not_save(pair, tmp_path, monkeypatch):
    output = tmp_path / "missing"
    unmatched = "q" if pair.address[5] != "q" else "p"
    args = ["generate", unmatched, "-o", str(output)]
    result = invoke([*args, "--max-attempts", "2"], CONFIRM)
    assert result.exit_code != 0
    assert "No match in 2 attempts" in result.output
    assert not output.exists()
    ticks = iter([1.0, 2.5])
    from epix_vanity import xite_cli
    from types import SimpleNamespace

    monkeypatch.setattr(xite_cli, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    result = invoke([*args, "--timeout", "1"], CONFIRM)
    assert "No match in 0 attempts" in result.output
    assert not output.exists()


def test_no_backup_or_profile_in_a_xite(tmp_path, pair):
    root = tmp_path / "site"
    root.mkdir()
    (root / "content.json").write_text("{}")
    result = invoke(["generate", pair.address[5], "-o", str(root / "backup")], CONFIRM)
    assert "outside the Xite" in result.output
    assert not (root / "backup").exists()
    with pytest.raises(ValueError, match="outside the Xite"):
        initialize_profile(pair, root / "node", Path(__file__))
    assert not (root / "node").exists()


def test_no_overwrite_or_partial_profiles(tmp_path, pair, monkeypatch):
    node = tmp_path / "node"
    node.mkdir()
    marker = node / "marker"
    marker.write_bytes(b"unchanged")
    with pytest.raises(FileExistsError):
        initialize_profile(pair, node, Path(__file__))
    assert marker.read_bytes() == b"unchanged"
    empty = tmp_path / "new"
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="did not confirm"):
        initialize_profile(pair, empty, Path(__file__))
    assert not empty.exists()


def test_init_rejects_shared_auth_and_owner_index(tmp_path, monkeypatch):
    from epix_vanity.core import xite_profile

    pair = XiteKeyPair.from_seed(bytes([2]) * 32, 42)
    monkeypatch.setattr(xite_profile, "auth_index", lambda address: pair.address_index)
    folder = tmp_path / "collision"
    with pytest.raises(ValueError, match="must be distinct"):
        initialize_profile(pair, folder, Path(__file__))
    assert not folder.exists()


@pytest.mark.parametrize("index", [None, 1, False, 0.0])
def test_init_rejects_missing_or_changed_recovery_index(index, tmp_path, monkeypatch):
    pair = XiteKeyPair.from_seed(bytes([2]) * 32, 0)
    folder = tmp_path / "invalid"
    path = folder / "data" / pair.address / "content.json"

    def wrong_index(command, **kwargs):
        if command[-2] != "siteSign":
            return
        draft = json.loads(path.read_text("utf-8"))
        assert draft.pop("address_index") == 0
        if index is not None:
            draft["address_index"] = index
        draft["inner_path"] = "content.json"
        draft["epix_publisher"] = {
            "v": 2,
            "secp256k1": base64.b64encode(pair.secp256k1).decode("ascii"),
            "ml_dsa_65": base64.b64encode(pair.ml_dsa_65).decode("ascii"),
        }
        draft["signs"] = {pair.address: "hybrid-v1:fixture"}
        path.write_text(json.dumps(draft), encoding="ascii")

    monkeypatch.setattr(subprocess, "run", wrong_index)
    with pytest.raises(ValueError, match="did not confirm"):
        initialize_profile(pair, folder, Path(__file__))
    assert not folder.exists()


def test_bad_backup_never_invokes_the_server(tmp_path, pair, monkeypatch):
    import sys

    command = ["init", "--data-dir", str(tmp_path / "empty"), "--server", sys.executable]
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: pytest.fail("Server called"))
    blob = seal_backup(pair, PASSWORD)
    result = invoke(command, f"{blob}\nwrong\n")
    assert result.exit_code != 0
    assert "Invalid Xite backup or password" in result.output
    assert blob not in result.output
    assert_redacted(result.output, pair)
    assert not (tmp_path / "empty").exists()


@pytest.fixture
def server():
    if not os.getenv("EPIX_SERVER"):
        pytest.skip("Set EPIX_SERVER to the #887 epix-server")
    return Path(os.environ["EPIX_SERVER"]).resolve(strict=True)


def run_server(server, folder, *args):
    # siteCreate writes the owner private key to stdout. Do not capture it
    # in test diagnostics, even for this disposable profile.
    subprocess.run(
        [str(server), "--data-dir", str(folder), *args],
        cwd=folder,
        env={**os.environ, "EPIX_DATA_DIR": str(folder)},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
        timeout=90,
    )


def test_live_epixnet_restore_and_resign(tmp_path, server):
    path = tmp_path / "publisher"
    result = invoke(["generate", "q", "-o", str(path), "--max-attempts", "2048"], CONFIRM)
    assert result.exit_code == 0, result.output
    blob = path.read_text("ascii").strip()
    assert blob.startswith("epix-xite-v2:")
    keys = open_backup(blob, PASSWORD)
    assert type(keys.address_index) is int
    assert keys.address.startswith("epix1q")
    assert_redacted(result.output, keys)

    def initialize(folder, options, answers):
        result = invoke(
            ["init", "--data-dir", str(folder), "--server", str(server), *options], answers
        )
        assert result.exit_code == 0, result.output
        assert blob not in result.output
        assert_redacted(result.output, keys)
        if os.name == "posix":
            assert (folder / "private" / "users.json").stat().st_mode & 0o077 == 0
        return folder / "data" / keys.address

    first = initialize(tmp_path / "node A", ["--backup", str(path)], PASSWORD + "\n")
    original = json.loads((first / "content.json").read_text())
    restored = tmp_path / "node B"
    site = initialize(restored, [], blob + "\n" + PASSWORD + "\n")
    (site / "index.html").write_text("<h1>Second update from a restored backup</h1>")
    for command in ("siteSign", "siteVerify"):
        run_server(server, restored, command, keys.address)
    text = (site / "content.json").read_text()
    assert_redacted(text, keys)
    updated = json.loads(text)
    assert updated["address"] == original["address"] == keys.address
    assert updated["epix_publisher"] == original["epix_publisher"]
    assert updated["epix_publisher"]["v"] == 2
    assert updated["files"] != original["files"]
    assert updated["signs"][keys.address].startswith("hybrid-v1:")
    assert updated["signs"] != original["signs"]
    assert updated["address_index"] == original["address_index"] == keys.address_index
    recovered = XiteKeyPair.from_seed(keys.master_seed, updated["address_index"])
    assert recovered.address == updated["address"]


def test_live_recover_epixnet_created_xite_from_seed_and_signed_index(tmp_path, server):
    """Use the Rust implementation as the independent source of both keys."""
    source = tmp_path / "EpixNet profile"
    source.mkdir()
    run_server(server, source, "siteCreate")
    users = json.loads((source / "private" / "users.json").read_text("utf-8"))
    master_address, user = next(iter(users.items()))
    seed = bytes.fromhex(user["master_seed"])
    # The signed index and seed must suffice. Ignore the saved owner key.
    roots = (source / "data").glob("epix1*/content.json")
    original = next(
        root
        for root in (json.loads(path.read_text("utf-8")) for path in roots)
        if "address_index" in root
    )
    run_server(server, source, "siteVerify", original["address"])
    recovered = XiteKeyPair.from_seed(seed, original["address_index"])
    assert recovered.master_address == master_address
    assert recovered.address == original["address"]
    assert original["epix_publisher"] == {
        "v": 2,
        "secp256k1": base64.b64encode(recovered.secp256k1).decode("ascii"),
        "ml_dsa_65": base64.b64encode(recovered.ml_dsa_65).decode("ascii"),
    }
    site = initialize_profile(recovered, tmp_path / "recovered", server)
    restored = json.loads((site / "content.json").read_text("utf-8"))
    assert restored["address_index"] == original["address_index"]
    assert restored["epix_publisher"] == original["epix_publisher"]


def test_live_legacy_backup_preserves_independent_owner(tmp_path, server, pair):
    backup = tmp_path / "legacy.epixkey"
    blob = seal_backup(pair, PASSWORD)
    assert blob.startswith("epix-xite-v1:")
    backup.write_text(blob + "\n", encoding="ascii")
    folder = tmp_path / "legacy profile"
    result = invoke(
        ["init", "--backup", str(backup), "--data-dir", str(folder), "--server", str(server)],
        PASSWORD + "\n",
    )
    assert result.exit_code == 0, result.output
    assert_redacted(result.output, pair)
    assert blob not in result.output
    site = folder / "data" / pair.address
    manifest = json.loads((site / "content.json").read_text("utf-8"))
    assert manifest["epix_publisher"]["v"] == 2
    assert manifest["signs"][pair.address].startswith("hybrid-v1:")
    assert "address_index" not in manifest


def test_native_format_is_independent_of_chain_config(tmp_path, pair):
    from epix_vanity.core.config import EpixConfig
    from epix_vanity.core.crypto import EpixCrypto

    config = {"bech32Config": {"bech32PrefixAccAddr": "test"}}
    path = tmp_path / "chain.json"
    path.write_text(json.dumps(config))
    account = EpixCrypto(EpixConfig.from_dict(config)).generate_keypair()
    assert account.address.startswith("test1")
    result = CliRunner().invoke(
        cli,
        [
            "--config",
            str(path),
            "xite",
            "generate",
            pair.address[5:7],
            "--show-backup",
            "--max-attempts",
            "1",
        ],
        input=CONFIRM,
    )
    assert result.exit_code == 0, result.output
    assert pair.address in result.output
    assert_redacted(result.output, pair)
