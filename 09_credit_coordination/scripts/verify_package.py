from __future__ import annotations
import argparse, subprocess, sys, tempfile, zipfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="credit-coordination-extract-") as d:
        root = Path(d)
        with zipfile.ZipFile(a.zip) as z:
            z.extractall(root)
        pkg = root / "09_credit_coordination"
        if not (pkg / "credit_coordination").is_dir():
            raise SystemExit("package root missing")
        commands = [
            [sys.executable, "-m", "pytest", "-q", "tests"],
            [
                sys.executable,
                "-m",
                "credit_coordination.experiments",
                "plan",
                "--config",
                "configs/smoke.json",
                "--out",
                str(root / "plan"),
            ],
            [
                sys.executable,
                "-m",
                "credit_coordination.verification",
                "--device",
                "cpu",
                "--dtype",
                "float64",
                "--out",
                str(root / "verification"),
            ],
        ]
        for cmd in commands:
            subprocess.run(cmd, cwd=pkg, check=True)
    print("FRESH_EXTRACTION_PACKAGE_CHECK_PASS")


if __name__ == "__main__":
    main()
