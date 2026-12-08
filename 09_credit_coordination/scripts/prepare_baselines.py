"""Fetch exact upstream baseline revisions outside the package source tree."""

from __future__ import annotations
import argparse, subprocess
from pathlib import Path

SOURCES = {
    "ffa-theory": (
        "https://github.com/Zhaoxian-Wu/ffa-theory.git",
        "acb343c5b53149ca790b397b68433c18468f000e",
    ),
    "deeperforward": (
        "https://github.com/tobysunsun/deeperforward.git",
        "f6f5e481a5fa97f89a73c9de3049f5239117ca35",
    ),
}


def ensure_checkout(name, url, commit, dest):
    dest = Path(dest)
    created = not dest.exists()
    if created:
        subprocess.run(
            ["git", "clone", "--filter=blob:none", url, str(dest)], check=True
        )
        subprocess.run(
            ["git", "fetch", "--depth", "1", "origin", commit], cwd=dest, check=True
        )
        subprocess.run(["git", "checkout", "--detach", commit], cwd=dest, check=True)
    actual = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=dest, text=True
    ).strip()
    if actual != commit:
        raise RuntimeError(
            f"{name}: existing checkout is at {actual}; expected {commit}; use a fresh --dest"
        )
    actual = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=dest, text=True
    ).strip()
    if actual != commit:
        raise RuntimeError(f"{name}: pinned revision mismatch {actual}")
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=dest, text=True
    ).strip()
    if dirty:
        raise RuntimeError(
            f"{name}: tracked modifications exist; refusing to use checkout"
        )
    return str(dest.resolve())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dest", default="/kaggle/working/baselines")
    p.add_argument("--only", choices=tuple(SOURCES), action="append")
    a = p.parse_args()
    root = Path(a.dest)
    root.mkdir(parents=True, exist_ok=True)
    for name in a.only or SOURCES:
        url, commit = SOURCES[name]
        path = ensure_checkout(name, url, commit, root / name)
        print(f"{name}\t{commit}\t{path}")
        print(
            "No license file was included in the audited revisions; source is kept external and not redistributed."
        )


if __name__ == "__main__":
    main()
