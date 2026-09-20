"""Create SHA-256 checksums for the versioned reproducibility release."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "release_manifest_sha256.csv"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    rows = []
    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        excluded_roots = {".git", ".venv", "outputs"}
        if (
            not path.is_file()
            or path == MANIFEST
            or "__pycache__" in path.parts
            or relative.parts[0] in excluded_roots
        ):
            continue
        rows.append({
            "Relative_path": relative.as_posix(),
            "Bytes": path.stat().st_size,
            "SHA256": digest(path),
        })
    pd.DataFrame(rows).to_csv(MANIFEST, index=False, encoding="utf-8-sig")
    print(MANIFEST)


if __name__ == "__main__":
    main()
