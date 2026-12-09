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


def test_reporting_named_identity_e4_cells_and_cnn_depth_pairing(tmp_path):
    campaign = tmp_path / "campaign"
    baseline = {
        "protocol": "theory_aligned",
        "dataset": "cifar10",
        "method": "ranking_ffa",
        "objective": "mean-layer paired ranking",
        "source_commit": "abc123",
        "split_policy": "stratified-90-10",
        "architecture_family": "cnn",
        "architecture": "cnn3",
        "depth": 3,
        "physical_block_count": 3,
        "width": 8,
        "epochs": 1,
        "batch_size": 4,
        "lr": 0.01,
        "threshold_policy": "fixed",
        "calibrated_threshold": 0.2,
        "optimizer": "SGD",
        "horizon": 1,
        "spectral_rho": 0.0,
    }

    def add_run(run_id, seed, config, value):
        run = campaign / "runs" / run_id
        run.mkdir(parents=True)
        (run / "config_resolved.json").write_text(
            json.dumps({**config, "run_id": run_id, "seed": seed})
        )
        (run / "status.json").write_text(
            json.dumps({"run_id": run_id, "status": "ok", "completed_epochs": 1})
        )
        (run / "training.csv").write_text(
            "run_id,epoch,val_acc,candidate_cross_entropy,validation_pair_loss\n"
            f"{run_id},1,0.7,0.8,0.3\n"
        )
        (run / "credit.csv").write_text(
            "run_id,epoch,probe_id,CUE,gradient_kind,objective,row_type\n"
            f"{run_id},1,0,{value},actual_local,mean-layer paired ranking,probe\n"
            f"{run_id},1,,99,actual_local,mean-layer paired ranking,aggregate\n"
            f"{run_id},1,1,{value},actual_bp,backprop,probe\n"
        )

    for horizon in (1, 3):
        for rho in (0.0, 0.5):
            for seed in (11, 12):
                config = {
                    **baseline,
                    "horizon": horizon,
                    "spectral_rho": rho,
                    "calibrated_threshold": 0.15 + seed / 100,
                }
                add_run(
                    f"e4-{horizon}-{rho}-{seed}",
                    seed,
                    config,
                    horizon + rho + seed / 100,
                )
    # Distinct source/objective/split conditions must never pool with E4.
    changed = {
        **baseline,
        "objective": "different objective",
        "source_commit": "def456",
        "split_policy": "different split",
    }
    add_run("other-condition", 11, changed, 0.95)
    # Pair CNN depth in-family while retaining the declared recipe family.
    for depth, architecture in ((3, "cnn3"), (6, "cnn6")):
        for seed in (21, 22):
            config = {
                **baseline,
                "method": "cnn_recipe",
                "depth": depth,
                "physical_block_count": depth,
                "architecture": architecture,
                "horizon": 1,
                "spectral_rho": 0.0,
            }
            add_run(f"depth-{depth}-{seed}", seed, config, depth + seed / 100)

    out = tmp_path / "report"
    report(campaign, out)
    with (out / "seed_statistics.csv").open(newline="", encoding="utf-8") as stream:
        stats = list(csv.DictReader(stream))
    e4 = next(
        row
        for row in stats
        if row["metric"] == "CUE"
        and row["condition"].startswith("epoch=1|gradient=actual_local")
        and row.get("horizon") == "1"
        and row.get("spectral_rho") == "0.0"
        and row.get("method") == "ranking_ffa"
        and row.get("source_commit") == "abc123"
    )
    assert e4["n_seeds"] == "2" and e4["observations_before_seed_aggregation"] == "2"
    assert float(e4["mean"]) < 99  # aggregate rows are never averaged as probes
    assert any(row["metric"] == "candidate_cross_entropy" for row in stats)
    assert any(row["metric"] == "validation_pair_loss" for row in stats)
    assert any(
        row["metric"] == "CUE" and "gradient=actual_bp" in row["condition"]
        for row in stats
    )
    with (out / "factorial_contrasts.csv").open(newline="", encoding="utf-8") as stream:
        factorial = list(csv.DictReader(stream))
    assert any(
        row["contrast"] == "horizon_x_spectral_rho"
        and row["n_paired_seeds"] == "2"
        and row["family_id"]
        for row in factorial
    )
    with (out / "paired_contrasts.csv").open(newline="", encoding="utf-8") as stream:
        contrasts = list(csv.DictReader(stream))
    depth = [
        row for row in contrasts if row["axis"] == "depth" and row["n_pairs"] == "2"
    ]
    assert depth and all(row["family_id"] for row in depth)
