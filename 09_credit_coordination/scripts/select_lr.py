"""Fill pre-declared ``lr_table`` entries from a completed LR-grid campaign (G1/G1b/G5-grid).

Selection rule (FORMULATION v1, section 7): for every method@depth[@optimizer]
cell, pick the grid LR with the best *final-epoch validation accuracy*; break ties
by the lower final validation pair loss. Runs that failed or diverged are skipped.
A choice at the edge of the grid is reported and makes the script exit non-zero
unless ``--allow-edge`` is given, because the grid must then be extended.

Usage:
  python scripts/select_lr.py --grid-out <g1 output root> \
      --target configs/g2_depth_main.json --target configs/g3_first_order.json [--write]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path


def final_validation(run_dir: Path):
    path = run_dir / "training.csv"
    if not path.exists():
        return None
    rows = [r for r in csv.DictReader(path.open(encoding="utf-8")) if r.get("val_acc")]
    if not rows:
        return None
    last = max(rows, key=lambda r: int(r["epoch"]))
    acc = float(last["val_acc"])
    loss = float(last.get("validation_pair_loss") or last.get("val_loss") or math.inf)
    if not math.isfinite(acc) or not math.isfinite(loss):
        return None
    return acc, loss


def cell_key(job: dict, with_optimizer: bool) -> str:
    key = f"{job['method']}@{int(job['depth'])}"
    return f"{key}@{job.get('optimizer', 'SGD')}" if with_optimizer else key


def select(grid_out: Path, with_optimizer: bool):
    plan = json.loads((grid_out / "plan.json").read_text())
    cells: dict[str, list] = {}
    grid_values: dict[str, set] = {}
    for job in plan["runs"]:
        key = cell_key(job, with_optimizer)
        grid_values.setdefault(key, set()).add(float(job["base_lr"]))
        status_path = grid_out / "runs" / job["run_id"] / "status.json"
        if not status_path.exists():
            continue
        if json.loads(status_path.read_text()).get("status") != "ok":
            continue
        result = final_validation(grid_out / "runs" / job["run_id"])
        if result is not None:
            cells.setdefault(key, []).append((float(job["base_lr"]), *result))
    table, report = {}, []
    for key, values in sorted(grid_values.items()):
        candidates = cells.get(key, [])
        if not candidates:
            report.append(dict(cell=key, status="NO_COMPLETED_RUN"))
            continue
        lr, acc, loss = max(candidates, key=lambda t: (t[1], -t[2]))
        edge = lr in (min(values), max(values))
        table[key] = lr
        report.append(
            dict(
                cell=key,
                lr=lr,
                val_acc=acc,
                val_pair_loss=loss,
                at_grid_edge=edge,
                grid=sorted(values),
            )
        )
    return table, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid-out", type=Path, required=True)
    ap.add_argument("--target", type=Path, action="append", default=[])
    ap.add_argument(
        "--with-optimizer",
        action="store_true",
        help="key cells as method@depth@optimizer (G1b Adam grid)",
    )
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--allow-edge", action="store_true")
    a = ap.parse_args()
    table, report = select(a.grid_out, a.with_optimizer)
    print(json.dumps(report, indent=2))
    edges = [r["cell"] for r in report if r.get("at_grid_edge")]
    for target in a.target:
        config = json.loads(target.read_text())
        lr_table = config.get("lr_table") or {}
        filled = []
        for key, value in list(lr_table.items()):
            if isinstance(value, str) and value.startswith("FILL"):
                # Exact cell first; a bare method key takes the per-depth cells.
                if key in table:
                    lr_table[key] = table[key]
                    filled.append(key)
                elif "@" not in key:
                    for cell, lr in table.items():
                        if cell.split("@")[0] == key and (
                            int(cell.split("@")[1]) in config["depths"]
                        ):
                            lr_table[cell] = lr
                            filled.append(cell)
                    if any(c.split("@")[0] == key for c in filled):
                        del lr_table[key]
        config["lr_table"] = lr_table
        missing = [k for k, v in lr_table.items() if isinstance(v, str)]
        print(f"{target}: filled {filled}; still unfilled {missing}")
        if a.write:
            target.write_text(json.dumps(config, indent=2) + "\n")
    if edges and not a.allow_edge:
        print(f"GRID EDGE selected for {edges}: extend the grid before freezing.")
        sys.exit(2)


if __name__ == "__main__":
    main()
