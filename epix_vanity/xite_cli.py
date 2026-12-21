"""EpixNet publishing commands, separate from chain wallet generation."""

import math
import os
from pathlib import Path
import subprocess
import time
from typing import Optional

import click

from .utils.patterns import PatternType, PatternValidator


@click.group()
def xite():
    """Create and restore native hybrid EpixNet Xites."""
    try:
        from .core import xite_backup, xite_profile  # noqa: F401
    except ImportError:
        raise click.ClickException(
            'Install Xite support with python -m pip install "epix-vanity[xite]"'
        ) from None


@xite.command()
@click.argument("pattern")
@click.option("--type", "kind", type=click.Choice([p.value for p in PatternType]), default="prefix")
@click.option("--max-attempts", type=click.IntRange(min=1))
@click.option("--timeout", type=float, help="Stop after this many seconds.")
@click.option("--output", "-o", type=click.Path(path_type=Path), help="New encrypted backup file.")
@click.option(
    "--show-backup", is_flag=True, help="Display the encrypted backup instead of saving it."
)
def generate(
    pattern: str,
    kind: str,
    max_attempts: Optional[int],
    timeout: Optional[float],
    output: Optional[Path],
    show_backup: bool,
):
    """Pick a new Xite whose address matches PATTERN after epix1."""
    from cryptography.exceptions import UnsupportedAlgorithm
    from .core.xite import XiteKeyPair
    from .core.xite_backup import MAX_PASSWORD_BYTES, seal_backup
    from .core.xite_profile import check_private_path, write_private

    if (output is not None) == show_backup:
        raise click.UsageError("Choose either --output FILE or --show-backup")
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        raise click.BadParameter("Expected a positive number of seconds", param_hint="--timeout")
    validator = PatternValidator("epix")
    try:
        matcher = validator.create_pattern(pattern, kind)
        if kind != "regex" and len(pattern) > 58:
            raise ValueError("A native address has only 58 characters after epix1")
        if output is not None:
            check_private_path(output)
            if os.path.lexists(output):
                raise ValueError("Choose a new backup file. Existing files are never replaced.")
        password = click.prompt("Backup passphrase", hide_input=True, confirmation_prompt=True)
        if len(password.strip()) < 12 or len(password.encode("utf-8")) > MAX_PASSWORD_BYTES:
            raise ValueError("Choose a passphrase of at least 12 characters and at most 1024 bytes")
        deadline = time.monotonic() + timeout if timeout is not None else None
        attempts = 0
        while max_attempts is None or attempts < max_attempts:
            if deadline is not None and time.monotonic() >= deadline:
                break
            pair = XiteKeyPair.generate()
            attempts += 1
            if not validator.matches_pattern(pair.address, matcher):
                continue
            backup = seal_backup(pair, password)
            if output is not None:
                write_private(output, backup + "\n")
            click.echo(f"Hybrid Xite (secp256k1 + ML-DSA-65)  {pair.address}")
            if show_backup:
                click.echo(backup)
            else:
                click.echo(f"Encrypted backup saved to {output}")
            return
        raise click.ClickException(f"No match in {attempts} attempts. No keys were saved.")
    except UnsupportedAlgorithm:
        raise click.ClickException("This cryptography backend lacks Xite signing support") from None
    except (OSError, ValueError) as error:
        raise click.ClickException(str(error)) from None


@xite.command("init")
@click.option(
    "--backup",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Read the encrypted backup from a file instead of a hidden prompt.",
)
@click.option(
    "--data-dir",
    type=click.Path(file_okay=False, path_type=Path),
    required=True,
    help="New isolated EpixNet profile. Stores decrypted signing keys.",
)
@click.option(
    "--server",
    type=click.Path(exists=True, dir_okay=False, executable=True, path_type=Path),
    required=True,
    help="Trusted epix-server executable with native Xite support.",
)
def init_profile(backup: Optional[Path], data_dir: Path, server: Path):
    """Write a private signing profile and verify a new starter Xite."""
    from cryptography.exceptions import UnsupportedAlgorithm
    from .core.xite_backup import BACKUP_LENGTH, open_backup
    from .core.xite_profile import initialize_profile

    if os.path.lexists(data_dir):
        raise click.ClickException(
            "Choose a new data directory. Existing profiles are never changed."
        )
    click.echo(f"This will store decrypted publishing keys in {data_dir / 'private'}.")
    try:
        if backup:
            with backup.open("rb") as stream:
                raw = stream.read(BACKUP_LENGTH + 3)
            blob = raw.decode("ascii").removesuffix("\n").removesuffix("\r")
        else:
            blob = click.prompt("Encrypted Xite backup", hide_input=True)
        password = click.prompt("Backup passphrase", hide_input=True)
        pair = open_backup(blob, password)
        site = initialize_profile(pair, data_dir, server)
    except subprocess.SubprocessError:
        raise click.ClickException(
            "EpixNet signing or verification failed. Check the server version."
        ) from None
    except UnsupportedAlgorithm:
        raise click.ClickException("This cryptography backend lacks Xite signing support") from None
    except (OSError, ValueError) as error:
        raise click.ClickException(str(error)) from None
    click.echo(f"Verified hybrid Xite  {pair.address}")
    click.echo(f"Public files  {site}")
