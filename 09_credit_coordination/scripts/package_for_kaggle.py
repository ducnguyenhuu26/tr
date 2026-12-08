from __future__ import annotations
import argparse, hashlib, json, subprocess, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out", type=Path, default=HERE.parent / "credit_coordination_kaggle.zip"
    )
    a = ap.parse_args()
    root = HERE
    include = [
        root / "README.md",
        root / "IMPLEMENTATION_REPORT.md",
        root / "BASELINE_PROVENANCE.md",
        root / "KAGGLE_REPO_README.md",
        root / "requirements-extra.txt",
    ] + [
        p
        for p in root.rglob("*")
        if p.is_file()
        and not any(x in p.parts for x in ("results", "__pycache__", ".pytest_cache"))
        and p.name != "IMPLEMENTATION_REPORT.md"
    ]
    include = sorted(set(include))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root.parent, text=True
        ).strip()
    except Exception:
        commit = "unknown"
    source_meta = {
        "upstream_commit": commit,
        "package": "09_credit_coordination",
        "redistribution": "patch-only; no upstream source bundled",
    }
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in include:
            z.write(p, Path("09_credit_coordination") / p.relative_to(root))
        z.writestr(
            "09_credit_coordination/package_manifest.json",
            json.dumps(source_meta, indent=2) + "\n",
        )
    h = hashlib.sha256(a.out.read_bytes()).hexdigest()
    meta = {
        "archive": str(a.out.resolve()),
        "bytes": a.out.stat().st_size,
        "sha256": h,
        "upstream_commit": commit,
        "included_files": len(include) + 1,
        "redistribution": "patch-only; no upstream source bundled",
    }
    a.out.with_suffix(a.out.suffix + ".manifest.json").write_text(
        json.dumps(meta, indent=2) + "\n"
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
