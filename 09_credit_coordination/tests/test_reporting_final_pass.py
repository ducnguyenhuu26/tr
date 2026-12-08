import csv
import json

from credit_coordination.reporting import report
from credit_coordination.archive import export_results


def test_reporting_uses_condition_identity_union_schema_and_spectral_rows(tmp_path):
    campaign = tmp_path / "campaign"
    for run_id, seed, calibrated, raw_cue in (
        ("seed-a", 1, 1.7, 0.2),
        ("seed-b", 2, 2.4, 0.6),
    ):
        run = campaign / "runs" / run_id
        run.mkdir(parents=True)
        config = {
            "run_id": run_id,
            "protocol": "theory_aligned",
            "dataset": "cifar10",
            "method": "ranking_ffa",
            "architecture": "cnn3",
            "depth": 3,
            "width": 8,
            "epochs": 1,
            "batch_size": 4,
            "lr": 0.01,
            "base_lr": 0.01,
            "threshold": 2.0,
            "threshold_policy": "validation_calibrated",
            "calibrated_threshold": calibrated,
            "lr_scaling": "fixed",
            "horizon": 1,
            "spectral_rho": 0.5,
            "optimizer": "SGD",
            "seed": seed,
        }
        (run / "config_resolved.json").write_text(json.dumps(config))
        (run / "status.json").write_text(
            json.dumps({"run_id": run_id, "status": "ok", "completed_epochs": 1})
        )
        (run / "credit.csv").write_text(
            "run_id,epoch,CUE,ELC,actual_bp_CUE\n" f"{run_id},1,{raw_cue},,\n"
        )
        (run / "spectral.csv").write_text(
            "run_id,epoch,raw_CUE,applied_CUE,raw_D,raw_O,precision\n"
            f"{run_id},1,{raw_cue},{raw_cue / 2},1,2,float32_svd_float64_scalar_reductions\n"
        )

    out = tmp_path / "report"
    result = report(campaign, out)
    assert result["seed_statistics_rows"] >= 2
    with (out / "seed_statistics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    spectral = next(
        row
        for row in rows
        if row["condition"] == "epoch=1" and row["metric"] == "raw_CUE"
    )
    assert spectral["n_seeds"] == "2"
    assert abs(float(spectral["mean"]) - 0.4) < 1e-12
    with (out / "credit.csv").open(newline="", encoding="utf-8") as stream:
        credit_rows = list(csv.DictReader(stream))
    assert "actual_bp_CUE" in credit_rows[0]
    assert "ELC" in credit_rows[0]


def test_archive_export_is_atomic_and_excludes_temporary_worker_files(tmp_path):
    source = tmp_path / "results"
    destination = tmp_path / "persistent"
    source.mkdir()
    (source / "status.json").write_text('{"status":"ok"}')
    (source / "checkpoint.pt.tmp").write_text("partial")
    (source / "worker.lock").write_text("leased")
    archive = export_results(source, destination, "campaign")
    import zipfile

    with zipfile.ZipFile(archive) as bundle:
        assert bundle.namelist() == ["status.json"]
    assert archive.is_file()
