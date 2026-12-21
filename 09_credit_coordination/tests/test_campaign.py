"""Stage runner: resume, learning-rate selection, grid extension, stale locks."""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import campaign as C  # noqa: E402
from credit_coordination.datasets_v2 import DecodedCIFARDataset  # noqa: E402


def test_batched_fetch_equals_item_fetch():
    data = np.random.default_rng(0).integers(0, 256, (40, 32, 32, 3), dtype=np.uint8)
    base = SimpleNamespace(data=data, targets=[i % 10 for i in range(40)])
    for stats in ((None, None), ((0.4, 0.5, 0.6), (0.2, 0.3, 0.25))):
        ds = DecodedCIFARDataset(base, *stats)
        order = [7, 3, 39, 3, 0]
        for (x, y), i in zip(ds.__getitems__(order), order):
            assert torch.equal(x, ds[i][0]) and y == ds[i][1]


def fake_launch(best, log):
    """Finish every job; accuracy peaks at ``best`` (one LR for all cells)."""

    def launch(self, config_path, out, dataset, batch, hours):
        for job in batch:
            log.append((Path(out).name, job["seed"], job["base_lr"]))
            rd = Path(out) / "runs" / job["run_id"]
            rd.mkdir(parents=True)
            (rd / "status.json").write_text('{"status": "ok"}')
            acc = 1 / (1 + abs(np.log(job["base_lr"] / best)))
            (rd / "training.csv").write_text(
                f"epoch,val_acc,validation_pair_loss\n1,{acc},1.0\n"
            )
        # The real runner leaves a filtered plan behind.
        (Path(out) / "plan.json").write_text(json.dumps({"runs": batch[:1]}))

    return launch


def test_campaign_selects_rates_and_runs_seed_by_seed(tmp_path, monkeypatch):
    log = []
    monkeypatch.setattr(C.Campaign, "launch", fake_launch(3.0, log))
    assert C.Campaign(tmp_path, tmp_path).run(1.0, until="g2")
    assert sum(name == "g1" for name, *_ in log) == 160
    main = [row for row in log if row[0] == "g2"]
    assert len(main) == 100 and {lr for *_, lr in main} == {3.0}
    assert [s for _, s, _ in main] == sorted(s for _, s, _ in main)
    # The full plan is restored and nothing is repeated on the next call.
    assert len(json.loads((tmp_path / "g1/plan.json").read_text())["runs"]) == 160
    count = len(log)
    assert C.Campaign(tmp_path, tmp_path).run(1.0, until="g2")
    assert len(log) == count


def test_edge_is_extended_once_then_stops(tmp_path, monkeypatch):
    log = []
    monkeypatch.setattr(C.Campaign, "launch", fake_launch(300.0, log))
    assert C.Campaign(tmp_path, tmp_path).run(1.0, until="g1")
    assert {lr for name, _, lr in log if name != "g1"} == {300.0, 1000.0}
    other = tmp_path / "far"
    monkeypatch.setattr(C.Campaign, "launch", fake_launch(1e6, []))
    with pytest.raises(C.CampaignStop, match="still at the edge"):
        C.Campaign(other, tmp_path).run(1.0, until="g1")


def test_other_commit_is_refused_but_a_finished_grid_is_reused(tmp_path, monkeypatch):
    log = []
    monkeypatch.setattr(C.Campaign, "launch", fake_launch(3.0, log))
    monkeypatch.setattr(C, "upstream_commit", lambda: "a" * 40)
    monkeypatch.setattr(C, "plan_quietly", lambda path, out: write_plan(path, out))

    def write_plan(path, out):
        runs = C.planned_jobs(path, C.upstream_commit())
        (Path(out) / "plan.json").write_text(json.dumps({"runs": runs}))

    assert C.Campaign(tmp_path, tmp_path).run(1.0, until="g1")
    monkeypatch.setattr(C, "upstream_commit", lambda: "b" * 40)
    with pytest.raises(C.CampaignStop, match="commit"):
        C.Campaign(tmp_path, tmp_path).run(1.0, until="g1")
    (tmp_path / "campaign.json").unlink()
    count = len(log)
    assert C.Campaign(tmp_path, tmp_path).run(1.0, until="g1")
    assert len(log) == count
    one = json.loads((tmp_path / "g1/plan.json").read_text())["runs"][0]["run_id"]
    (tmp_path / "g1/runs" / one / "status.json").write_text('{"status": "running"}')
    with pytest.raises(C.CampaignStop, match="unfinished"):
        C.Campaign(tmp_path, tmp_path).run(1.0, until="g1")


def test_only_locks_older_than_boot_are_removed(tmp_path):
    now = time.time()
    for name, started in (("old", now - 100), ("new", now)):
        rd = tmp_path / "runs" / name
        rd.mkdir(parents=True)
        (rd / "worker.lock").write_text(json.dumps({"pid": 1, "started": started}))
    assert C.clear_dead_locks(tmp_path, now - 50) == 1
    assert not (tmp_path / "runs/old/worker.lock").exists()
    assert (tmp_path / "runs/new/worker.lock").exists()


def test_cost_model_interpolates_measured_depths():
    costs = {4: 2.0, 16: 5.0, 64: 17.0}
    assert C.predict_seconds(costs, 16) == 5.0
    assert C.predict_seconds(costs, 8) == pytest.approx(3.0)
    assert C.predict_seconds(costs, 128) == pytest.approx(33.0)
    assert C.predict_seconds({4: 2.0}, 8) is None
