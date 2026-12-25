"""Code provenance for experiment outputs.

Records the git commit, whether the lab tree had uncommitted changes, and a
SHA-256 over the lab's Python and C sources, so a result can be matched to the exact
code that produced it even when it was generated from an uncommitted tree.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=LAB, capture_output=True, text=True, check=False
        ).stdout.strip()
    except OSError:
        return ""


def source_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(LAB.glob("ripple_lab/**/*.py")) + sorted(LAB.glob("ripple_lab/**/*.c")) + sorted(LAB.glob("experiments/*.py")):
        digest.update(path.relative_to(LAB).as_posix().encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def code_version() -> dict:
    return {
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "--", ".")),
        "source_sha256": source_hash(),
    }
