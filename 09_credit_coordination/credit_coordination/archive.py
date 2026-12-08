"""Atomic, user-directed result archive exports."""

from __future__ import annotations

import os
import tempfile
import zipfile
from pathlib import Path


def export_results(
    source: str | Path, destination: str | Path, campaign: str | None = None
) -> Path:
    """Write a consistent archive snapshot and atomically publish the ZIP."""
    source_path = Path(source).resolve()
    destination_path = Path(destination).resolve()
    if not source_path.is_dir():
        raise FileNotFoundError(f"result directory does not exist: {source_path}")
    try:
        destination_path.relative_to(source_path)
    except ValueError:
        pass
    else:
        raise ValueError("archive destination must be outside the source directory")
    destination_path.mkdir(parents=True, exist_ok=True)
    name = campaign or source_path.name
    if Path(name).name != name or name in {"", ".", ".."}:
        raise ValueError("campaign must be a plain archive basename")
    archive_path = destination_path / f"{name}.zip"
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{name}-", suffix=".zip.tmp", dir=destination_path, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
        with zipfile.ZipFile(temporary_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for file_path in sorted(source_path.rglob("*")):
                if not file_path.is_file() or file_path.name.endswith(".tmp"):
                    continue
                if file_path.name in {"worker.lock", ".DS_Store"}:
                    continue
                archive.write(file_path, file_path.relative_to(source_path))
        os.replace(temporary_path, archive_path)
        return archive_path
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
