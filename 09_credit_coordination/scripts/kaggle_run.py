"""Kaggle orchestration helper. Code/data inputs are read-only; results live in working."""

from __future__ import annotations
import argparse, shutil, subprocess, sys, zipfile
from pathlib import Path


def main():
    profiles = (
        "smoke",
        "gpu_smoke",
        "pilot",
        "paper_core",
        "cnn_arch_smoke",
        "e2_cifar10_cnn",
        "e2_cifar100_cnn",
        "e4_cnn3_spectral",
        "e5_cnn12_grouped",
        "e7_cnn_oracle",
        "e8_sgr",
        "e8_native_baselines",
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--profile", choices=profiles, default="smoke")
    ap.add_argument("--data-root")
    ap.add_argument("--out", default="/kaggle/working/credit_results")
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--devices")
    ap.add_argument("--seeds")
    ap.add_argument("--depths")
    a = ap.parse_args()
    root = Path("/kaggle/working/credit-coordination")
    out = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.zip) as z:
        z.extractall(root)
    package = root / "09_credit_coordination"
    if not (package / "credit_coordination").is_dir():
        raise SystemExit("Attached ZIP has no 09_credit_coordination package root")
    print(
        subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import torch,torchvision,shutil,sys;print({'python':sys.version,'torch':torch.__version__,'torchvision':torchvision.__version__,'cuda':torch.cuda.is_available(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'disk':shutil.disk_usage('/kaggle/working')})",
            ],
            text=True,
        )
    )
    req = package / "requirements-extra.txt"
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(req)], check=True)
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests"], cwd=package, check=True
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "credit_coordination.verification",
            "--device",
            "cpu",
            "--dtype",
            "float64",
            "--out",
            str(out / "verification"),
        ],
        cwd=package,
        check=True,
    )
    config = package / "configs" / (a.profile + ".json")
    plan = subprocess.run(
        [
            sys.executable,
            "-m",
            "credit_coordination.experiments",
            "plan",
            "--config",
            str(config),
            "--out",
            str(out),
        ],
        cwd=package,
        check=True,
    )
    gpu_devices = a.devices or ",".join(
        f"cuda:{i}" for i in range(__import__("torch").cuda.device_count())
    )
    worker_count = (
        a.workers
        if a.workers is not None
        else len([d for d in gpu_devices.split(",") if d.strip()])
    )
    device_args = [
        sys.executable,
        "-m",
        "credit_coordination.experiments",
        "run",
        "--config",
        str(config),
        "--out",
        str(out),
        "--devices",
        gpu_devices,
        "--workers",
        str(worker_count),
    ]
    if a.profile == "e8_native_baselines":
        source_root = "/kaggle/working/baselines"
        subprocess.run(
            [
                sys.executable,
                str(package / "scripts" / "prepare_baselines.py"),
                "--dest",
                source_root,
                "--only",
                "ffa-theory",
                "--only",
                "deeperforward",
            ],
            check=True,
        )
        device_args += [
            "--baseline-source-root",
            str(Path(source_root) / "ffa-theory"),
            "--deeperforward-source-root",
            str(Path(source_root) / "deeperforward"),
        ]
    cmd = device_args
    if a.data_root:
        cmd += ["--data-root", a.data_root]
    if a.max_hours is not None:
        cmd += ["--max-hours", str(a.max_hours)]
    if a.resume and a.profile != "e8_native_baselines":
        cmd += ["--resume"]
    if a.seeds:
        cmd += ["--seeds", a.seeds]
    if a.depths:
        cmd += ["--depths", a.depths]
    subprocess.run(cmd, cwd=package, check=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "credit_coordination.reporting",
            "--input",
            str(out),
            "--out",
            str(out / "report"),
            "--archive",
        ],
        cwd=package,
        check=True,
    )


if __name__ == "__main__":
    main()
