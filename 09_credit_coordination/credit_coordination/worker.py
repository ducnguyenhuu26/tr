"""One experiment per process so global RNG state is never shared by workers."""

from __future__ import annotations
import json, os, sys
from pathlib import Path
from .experiments import execute_job


def main(path: str) -> int:
    request = Path(path)
    data = json.loads(request.read_text(encoding="utf-8"))
    job = data["job"]
    out = Path(data["out"])
    rd = out / "runs" / job["run_id"]
    try:
        import torch

        if str(data.get("device", "cpu")).startswith("cpu"):
            torch.set_num_threads(1)
        status = execute_job(
            job,
            data["config"],
            data.get("data_root"),
            out,
            data["device"],
            data.get("max_hours"),
            bool(data.get("resume")),
        )
        status_path = rd / "status.json"
        if status_path.is_file():
            persisted = json.loads(status_path.read_text(encoding="utf-8"))
            status = {**persisted, **status}
        status["worker_pid"] = os.getpid()
        status["seed"] = job["seed"]
        temp = status_path.with_suffix(".json.worker.tmp")
        temp.write_text(json.dumps(status, indent=2), encoding="utf-8")
        os.replace(temp, status_path)
        return 0 if status.get("status") in {"ok", "pending_budget"} else 1
    except BaseException as exc:
        status = {
            "run_id": job["run_id"],
            "seed": job.get("seed"),
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "worker_pid": os.getpid(),
        }
        temp = rd / "status.json.worker.tmp"
        temp.write_text(json.dumps(status, indent=2), encoding="utf-8")
        os.replace(temp, rd / "status.json")
        raise


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
