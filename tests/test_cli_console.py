"""Run the wallet CLI on consoles that cannot print every character."""

import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
# None keeps the platform default, which is a legacy code page for Windows pipes.
ENCODINGS = [None, "cp1251:strict", "cp1252:strict", "cp437:strict", "utf-8:strict"]


def run_cli(encoding, *args):
    env = {**os.environ, "COLUMNS": "80"}
    env.pop("PYTHONIOENCODING", None)
    env.pop("PYTHONUTF8", None)
    if encoding is not None:
        env["PYTHONIOENCODING"] = encoding
    return subprocess.run(
        [sys.executable, "-m", "epix_vanity.cli", *map(str, args)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        timeout=60,
    )


def assert_no_encoding_error(result):
    for text in (b"Traceback", b"codec can't encode", b"Logging error"):
        assert text not in result.stderr, result.stderr


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_success_prints_and_saves_the_whole_key(tmp_path, encoding):
    # No legacy code page above can print both alphabets in this file name.
    output = tmp_path / "\u043a\u043b\u044e\u0447-\u9375.txt"
    log = tmp_path / "run.log"
    # Any address matches, so the first attempt succeeds.
    result = run_cli(
        encoding, "--log-file", log, "generate", ".", "--type", "regex",
        "--threads", "1", "-o", output,
    )

    assert_no_encoding_error(result)
    assert result.returncode == 0, result.stderr
    assert b"SUCCESS!" in result.stdout
    assert b"Results saved to" in result.stdout
    assert b"SUCCESS!" in log.read_bytes()

    key = re.search(r"Private Key: (?:0x)?([0-9a-f]{64})", output.read_text()).group(1)
    # The key wraps inside its cell, so join the rows before comparing.
    printed = re.sub(rb"[^0-9a-zA-Z]", b"", result.stdout)
    assert key.encode() in printed


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_failure_reports_the_reason(encoding):
    result = run_cli(encoding, "generate", "q" * 20, "--threads", "1", "--max-attempts", "1")

    assert_no_encoding_error(result)
    assert result.returncode == 0, result.stderr
    assert b"FAILED: Max attempts reached: 1" in result.stdout
