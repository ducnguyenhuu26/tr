import csv
import torch
from credit_coordination.sgr_runner import run
from credit_coordination.experiments import execute_job, make_jobs


def test_sgr_equation_executes_update_validation_checkpoint_and_resume(tmp_path):
    torch.set_num_threads(1)
    cfg = {
        "protocol": "smoke",
        "dataset": "synthetic",
        "examples": 12,
        "classes": 3,
        "seed": 8,
        "architecture": "cnn3",
        "width_multiplier": 0.0625,
        "epochs": 1,
        "batch_size": 4,
        "lr": 0.01,
        "sgr_lambda": 1.0,
    }
    result = run(cfg, tmp_path, device="cpu")
    assert result["status"] == "ok" and result["completed_epochs"] == 1
    checkpoint = torch.load(
        tmp_path / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    assert len(checkpoint["optimizers"]) == 3 and checkpoint["epoch"] == 1
    assert run(cfg, tmp_path, device="cpu", resume=True)["status"] == "ok"
    with (tmp_path / "training.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["epoch"]) for r in rows] == [0, 1] and all(
        r["official_test_evaluated"] == "False" for r in rows
    )


def test_common_runner_dispatches_sgr_baseline(tmp_path):
    torch.set_num_threads(1)
    cfg = {
        "protocol": "smoke",
        "dataset": "synthetic",
        "examples": 12,
        "classes": 3,
        "methods": ["sgr"],
        "architecture": "cnn3",
        "width_multiplier": 0.0625,
        "depths": [3],
        "seeds": [2],
        "epochs": 1,
        "width": 8,
        "batch_size": 4,
        "lr": 0.01,
    }
    job = make_jobs(cfg)[0]
    job["run_id"] = "sgr-common"
    status = execute_job(job, cfg, None, tmp_path, "cpu")
    assert (
        status["status"] == "ok"
        and (tmp_path / "runs" / "sgr-common" / "config_resolved.json").is_file()
    )
