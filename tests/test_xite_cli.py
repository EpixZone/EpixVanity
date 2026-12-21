"""Exercise Xite publishing and backup handling without a production profile."""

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


@pytest.mark.skipif(not os.getenv("EPIX_SERVER"), reason="Set EPIX_SERVER to the #887 epix-server")
def test_live_epixnet_restore_and_resign(tmp_path):
    server = Path(os.environ["EPIX_SERVER"]).resolve(strict=True)
    path = tmp_path / "publisher"
    result = invoke(["generate", "q", "-o", str(path), "--max-attempts", "2048"], CONFIRM)
    assert result.exit_code == 0, result.output
    blob = path.read_text("ascii").strip()
    keys = open_backup(blob, PASSWORD)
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
        subprocess.run(
            [str(server), "--data-dir", str(restored), command, keys.address],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            check=True,
            timeout=90,
        )
    text = (site / "content.json").read_text()
    assert_redacted(text, keys)
    updated = json.loads(text)
    assert updated["address"] == original["address"] == keys.address
    assert updated["epix_publisher"] == original["epix_publisher"]
    assert updated["epix_publisher"]["v"] == 2
    assert updated["files"] != original["files"]
    assert updated["signs"][keys.address].startswith("hybrid-v1:")
    assert updated["signs"] != original["signs"]
    assert "address_index" not in updated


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
