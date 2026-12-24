"""The test split stays closed unless every reported stage is finished."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_test import collect  # noqa: E402


def add(root, stage, name, status="ok", checkpoint=True):
    run = root / stage / "runs" / name
    run.mkdir(parents=True)
    (run / "status.json").write_text(json.dumps({"status": status}))
    if checkpoint:
        (run / "checkpoint.pt").write_bytes(b"")


def test_unfinished_missing_or_repeated_stages_are_refused(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    add(a, "g2", "x")
    add(b, "s1_inv", "y")
    tasks, problems = collect([a, b], ["g2", "s1_inv"])
    assert [(s, r.name) for s, r in tasks] == [("g2", "x"), ("s1_inv", "y")] and not problems
    assert collect([a, b], ["g2", "s1_sqrt"])[1]
    add(b, "g2", "z")
    assert collect([a, b], ["g2"])[1]
    add(b, "s1_none", "u", status="failed")
    assert collect([a, b], ["s1_none"])[1]
    add(b, "s3_width", "v", checkpoint=False)
    assert collect([a, b], ["s3_width"])[1]
