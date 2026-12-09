import csv
import torch
from credit_coordination.cnn_runner import run
from credit_coordination.experiments import (
    make_jobs,
    load_config,
    execute_job,
    schedule_jobs,
)


def test_cnn_runner_updates_and_resumes(tmp_path):
    torch.set_num_threads(1)
    cfg = {
        "protocol": "smoke",
        "dataset": "synthetic",
        "classes": 3,
        "examples": 12,
        "seed": 3,
        "architecture": "cnn3",
        "width_multiplier": 0.125,
        "method": "ranking_ffa",
        "batch_size": 4,
        "lr": 0.001,
        "epochs": 1,
    }
    result = run(cfg, tmp_path)
    assert result["status"] == "ok" and not result["official_test_evaluated"]
    saved = torch.load(
        tmp_path / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    assert saved["epoch"] == 1 and saved["optimizer"]["param_groups"]
    assert run(cfg, tmp_path, resume=True)["status"] == "ok"
    with (tmp_path / "training.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["epoch"]) for r in rows] == [0, 1] and int(
        rows[-1]["validation_examples"]
    ) == 3


def test_public_cnn_runner_smokes_strict_bp_grouped_and_spectral(tmp_path):
    torch.set_num_threads(1)
    configurations = (
        ("strict", "ranking_ffa", 1, 0.0),
        ("bp", "aggregate_bp", 1, 0.0),
        ("e4_h1_rho0", "ranking_ffa", 1, 0.0),
        ("e4_h1_rho1", "ranking_ffa", 1, 1.0),
        ("e4_h3_rho0", "ranking_ffa", 3, 0.0),
        ("e4_h3_rho1", "ranking_ffa", 3, 1.0),
    )
    for name, method, horizon, rho in configurations:
        output = tmp_path / name
        config = {
            "protocol": "smoke",
            "dataset": "synthetic",
            "classes": 3,
            "examples": 12,
            "seed": 9,
            "architecture": "cnn3",
            "width_multiplier": 0.0625,
            "method": method,
            "batch_size": 4,
            "lr": 0.001,
            "epochs": 1,
            "horizon": horizon,
            "spectral_rho": rho,
            "diagnostic_per_class": 1,
            "goodness_gram_pairs": 0,
            "spectral_diagnostics": name.startswith("e4_"),
        }
        result = run(config, output)
        assert result["status"] == "ok"
        training = list(csv.DictReader((output / "training.csv").open(newline="")))
        assert training[-1]["candidate_cross_entropy"] != ""
        if horizon > 1:
            credit = list(csv.DictReader((output / "credit.csv").open(newline="")))
            assert credit[-1]["gradient_kind"] == "executed_grouped_local"
            assert credit[-1]["balance_reason"]
            layers = list(csv.DictReader((output / "layer.csv").open(newline="")))
            assert any(
                row["gradient_kind"] == "executed_grouped_local" for row in layers
            )
        if name.startswith("e4_"):
            spectral = list(csv.DictReader((output / "spectral.csv").open(newline="")))
            assert spectral and spectral[-1]["raw_CUE"] != ""
            assert spectral[-1]["spectral_blocks"] != ""
            block_metrics = __import__("json").loads(spectral[-1]["spectral_blocks"])
            reference_d = horizon * sum(row["raw_dot"] for row in block_metrics)
            reference_o = horizon * sum(row["raw_O"] for row in block_metrics)
            assert float(spectral[-1]["raw_CUE"]) == __import__("pytest").approx(
                reference_d / reference_o, abs=1e-6
            )
            assert all(row["task_gradient_norm"] >= 0 for row in block_metrics)
        else:
            assert not (output / "spectral.csv").exists()


def test_common_experiment_job_dispatches_registered_cnn(tmp_path):
    cfg = {
        "protocol": "smoke",
        "dataset": "synthetic",
        "classes": 3,
        "examples": 12,
        "seed": 3,
        "architecture": "cnn3",
        "width_multiplier": 0.125,
        "methods": ["ranking_ffa"],
        "depths": [3],
        "seeds": [3],
        "epochs": 1,
        "width": 8,
        "batch_size": 4,
        "lr": 0.001,
    }
    job = make_jobs(cfg)[0]
    assert job["architecture"] == "cnn3"
    job["run_id"] = "cnn-integration-test"
    status = execute_job(job, cfg, None, tmp_path, "cpu")
    assert (
        status["status"] == "ok"
        and (tmp_path / "runs" / job["run_id"] / "checkpoint.pt").is_file()
    )
    from credit_coordination.reporting import report

    summary = report(tmp_path, tmp_path / "report")
    assert summary["seed_statistics_rows"] > 0


def test_two_cpu_device_workers_claim_and_finish_jobs(tmp_path):
    torch.set_num_threads(1)
    cfg = {
        "protocol": "smoke",
        "dataset": "synthetic",
        "classes": 3,
        "examples": 12,
        "architecture": "cnn3",
        "width_multiplier": 0.0625,
        "methods": ["ranking_ffa"],
        "depths": [3],
        "seeds": [4, 5],
        "epochs": 1,
        "width": 8,
        "batch_size": 4,
        "lr": 0.001,
        "diagnostic_per_class": 1,
    }
    jobs = make_jobs(cfg)
    for i, job in enumerate(jobs):
        job["run_id"] = f"parallel-{i}"
    statuses = schedule_jobs(jobs, cfg, None, tmp_path, ["cpu", "cpu"])
    assert [s["status"] for s in statuses] == ["ok", "ok"]
    assert all(
        not (tmp_path / "runs" / job["run_id"] / "worker.lock").exists() for job in jobs
    )
    resumed = schedule_jobs(jobs, cfg, None, tmp_path, ["cpu", "cpu"], resume=True)
    assert [s["skipped"] for s in resumed] == [
        "validated_completed_run",
        "validated_completed_run",
    ]
