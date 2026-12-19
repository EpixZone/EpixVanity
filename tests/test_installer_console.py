"""Exercise installer diagnostics without installing any dependencies."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class InstallerConsoleTests(unittest.TestCase):
    def check_diagnostic(self, script, directory, expected):
        for encoding in (None, "cp1251:strict"):
            with self.subTest(script=script, encoding=encoding):
                env = os.environ.copy()
                if encoding is not None:
                    env["PYTHONIOENCODING"] = encoding

                result = subprocess.run(
                    [sys.executable, str(ROOT / script)],
                    cwd=directory,
                    env=env,
                    capture_output=True,
                    timeout=30,
                )

                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertNotIn(b"Traceback", result.stderr)
                self.assertIn(expected, result.stdout)

    def test_missing_requirements(self):
        with tempfile.TemporaryDirectory() as directory:
            for script in ("install.py", "install_cpu_only.py", "setup_venv.py"):
                self.check_diagnostic(script, directory, b"requirements.txt not found")

    def test_existing_incomplete_virtual_environment(self):
        # Reach the reported creation message but stop safely before invoking pip.
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "requirements.txt").touch()
            (Path(directory) / "epix_venv").mkdir()
            self.check_diagnostic("setup_venv.py", directory, b"Virtual environment Python not found")
