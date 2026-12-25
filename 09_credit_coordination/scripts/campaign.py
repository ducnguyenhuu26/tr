"""Run the pre-registered campaign (docs/SCENARIOS.md) stage by stage, resumably.

  python scripts/campaign.py bench  --root ROOT
  python scripts/campaign.py status --root ROOT
  python scripts/campaign.py run    --root ROOT --data DATA --max-hours 5

Add ``--plan followup`` (and a new ROOT) for the follow-up study of FORMULATION 13,
``--plan confirm`` (and another new ROOT) for the runs of FORMULATION 14, and
``--plan deep`` (and another new ROOT) for the larger depths of FORMULATION 15, and
``--plan place`` (and another new ROOT) for the placement of shared weights of
FORMULATION 16. ``--plan night`` holds the place plan and the runs of FORMULATION 17.

``run`` continues from wherever the previous session stopped. It selects learning
rates from the finished grids, extends a grid once when the best value sits on its
edge, and writes the filled configs to ROOT/configs. Main stages run one seed at a
time, so every completed seed already gives a full figure.

Several jobs share one GPU. ``run`` measures the best number once per machine type.

DATA holds cifar10/, cifar100/ and fashion_mnist/ in torchvision layout.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PKG), str(PKG / "scripts")]

from credit_coordination.experiments import (  # noqa: E402
    load_config,
    make_jobs,
    plan_jobs,
    run_id,
    upstream_commit,
)
from select_lr import select  # noqa: E402

# (stage, config, grid stage that supplies its learning rates)
STAGES = [
    ("g1", "g1_lr_grid", None),
    ("g2", "g2_depth_main", "g1"),
    ("g3", "g3_first_order", "g1"),
    ("g1b", "g1b_adam_lr_grid", None),
    ("g4", "g4_geometry", "g1"),
    ("g4_adam", "g4_adam", "g1b"),
    ("g6grid_fashion", "g6_fashion_mnist_lr_grid", None),
    ("g6_fashion", "g6_fashion_mnist", "g6grid_fashion"),
    ("g6grid_cifar100", "g6_cifar100_lr_grid", None),
    ("g6_cifar100", "g6_cifar100", "g6grid_cifar100"),
]
for _blocks in (4, 8, 16):
    STAGES += [
        (f"g5grid_L{_blocks}", f"g5_residual_cnn_lr_grid_L{_blocks}", None),
        (f"g5_L{_blocks}", f"g5_residual_cnn_L{_blocks}", f"g5grid_L{_blocks}"),
    ]
FIXED = "fixed"  # the config already holds its learning rates
# Follow-up study (FORMULATION 13). Each family has its own grid, so one that stops
# at a grid edge does not hold up the others.
FOLLOWUP = [
    ("s1grid_sqrt", "s1_sqrt_lr_grid", None),
    ("s1_sqrt", "s1_sqrt", "s1grid_sqrt"),
    ("s1grid_inv", "s1_inv_lr_grid", None),
    ("s1_inv", "s1_inv", "s1grid_inv"),
    ("s1grid_none", "s1_none_lr_grid", None),
    ("s1_none", "s1_none", "s1grid_none"),
    ("s2_fashion", "s2_fashion_seeds", FIXED),
    ("s2_cifar100", "s2_cifar100_seeds", FIXED),
    ("s3grid_width", "s3_width_lr_grid", None),
    ("s3_width", "s3_width", "s3grid_width"),
]
# Confirmation of the scaling result on other data, and more seeds (FORMULATION 14).
CONFIRM = []
for _data in ("fashion", "cifar100"):
    for _scale in ("sqrt", "inv"):
        _name = f"{_data}_{_scale}"
        CONFIRM += [
            (f"r1grid_{_name}", f"r1_{_name}_lr_grid", None),
            (f"r1_{_name}", f"r1_{_name}", f"r1grid_{_name}"),
        ]
CONFIRM.append(("r2_width", "r2_width_seeds", FIXED))
# Larger depth at the rates already selected for L = 64 (FORMULATION 15).
DEEP = [
    (f"r3_{_data}_{_scale}", f"r3_{_data}_{_scale}", FIXED)
    for _data in ("cifar100", "cifar10", "fashion")
    for _scale in ("sqrt", "inv")
]
# Shared pair weights in the first or the last eighth of the blocks (FORMULATION 16).
PLACE = [(f"r4_{_data}", f"r4_{_data}", FIXED) for _data in ("cifar10", "cifar100", "fashion")]
# The same, at width 512, and updates turned to the task gradient (FORMULATION 17).
WIDE = [("r4_width", "r4_width", FIXED)]
ALIGN = [
    (f"r5_{_data}_{_scale}", f"r5_{_data}_{_scale}", FIXED)
    for _scale in ("sqrt", "inv")
    for _data in ("cifar100", "cifar10", "fashion")
]
PLANS = {
    "main": STAGES,
    "followup": FOLLOWUP,
    "confirm": CONFIRM,
    "deep": DEEP,
    "place": PLACE,
    "night": PLACE + ALIGN + WIDE,
}
MAX_ATTEMPTS = 2
MPS_DIR = "/tmp/ff-mps"


class CampaignStop(RuntimeError):
    """The campaign needs a decision or a fix from the person running it."""


class GridEdge(CampaignStop):
    """The best learning rate is still at the edge of an extended grid."""


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def planned_jobs(config_path, commit):
    config = load_config(config_path)
    jobs = make_jobs(config)
    for job in jobs:
        job["run_id"] = run_id(job, commit, config)
    return jobs


def job_state(out, job, attempts):
    status = read_json(Path(out) / "runs" / job["run_id"] / "status.json", {})
    if status.get("status") == "ok":
        return "ok"
    if attempts.get(job["run_id"], 0) >= MAX_ATTEMPTS and status.get("status") in (
        "failed",
        "oom",
    ):
        return "failed"
    return "pending"


def clear_dead_locks(out, booted):
    """Drop worker locks written before this machine booted.

    The runner tests a lock by PID only. On a new Colab VM the old PID may belong
    to an unrelated process, and the run would then be skipped silently.
    """
    removed = 0
    for lock in Path(out).glob("runs/*/worker.lock"):
        if (read_json(lock, {}) or {}).get("started", 0) < booted:
            lock.unlink()
            removed += 1
    return removed


def boot_time():
    try:
        for line in Path("/proc/stat").read_text().splitlines():
            if line.startswith("btime"):
                return float(line.split()[1])
    except OSError:
        pass
    return 0.0


def epoch_seconds(root):
    """Mean seconds per epoch by depth, from the MLP runs finished so far."""
    samples = {}
    for path in Path(root).glob("[grs][1-46]*/**/training.csv"):
        meta = read_json(path.parent / "config_resolved.json", {}) or {}
        if meta.get("architecture") or "depth" not in meta:
            continue
        with path.open(encoding="utf-8") as f:
            rows = sorted(csv.DictReader(f), key=lambda r: int(r["epoch"]))
        for a, b in zip(rows, rows[1:]):
            gap = float(b["elapsed_sec"]) - float(a["elapsed_sec"])
            if gap > 0:  # a resumed session restarts the clock
                samples.setdefault(int(meta["depth"]), []).append(gap)
    return {d: sum(v) / len(v) for d, v in sorted(samples.items())}


def predict_seconds(costs, depth):
    """Interpolate measured depths; scale linearly outside them. None if unmeasured."""
    if depth in costs:
        return costs[depth]
    if len(costs) < 2:
        return None
    known = sorted(costs)
    low = max([d for d in known if d < depth] or known[:1])
    high = min([d for d in known if d > depth] or known[-1:])
    if low == high:
        low, high = (known[0], known[1]) if depth < known[0] else known[-2:]
    slope = (costs[high] - costs[low]) / (high - low)
    return max(0.0, costs[low] + slope * (depth - low))


def worker_environment(mps):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    if mps:  # lets kernels of different processes overlap on the GPU
        env.update(CUDA_MPS_PIPE_DIRECTORY=MPS_DIR, CUDA_MPS_LOG_DIRECTORY=MPS_DIR)
    return env


def start_mps():
    """Start the NVIDIA multi-process service if this machine offers it."""
    Path(MPS_DIR).mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["nvidia-cuda-mps-control", "-d"],
            env=worker_environment(True),
            capture_output=True,
            timeout=20,
        )
        return True  # an already running daemon also lands here
    except (OSError, subprocess.SubprocessError):
        return False


def throughput(count, mps, device, seconds=8.0, depth=64):
    """Total training steps per second of ``count`` simultaneous processes."""
    command = [sys.executable, "-m", "credit_coordination.bench", "--device", device]
    command += ["--seconds", str(seconds), "--depth", str(depth)]
    children = [
        subprocess.Popen(
            command,
            cwd=PKG,
            env=worker_environment(mps),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        for _ in range(count)
    ]
    guard = threading.Timer(180, lambda: [c.kill() for c in children])
    guard.start()
    try:
        if any(c.stdout.readline().strip() != "ready" for c in children):
            return 0.0
        for c in children:
            c.stdin.write("go\n")
            c.stdin.flush()
        return sum(float(c.stdout.readline() or "nan") for c in children)
    except (OSError, ValueError):
        return 0.0
    finally:
        guard.cancel()
        for c in children:
            c.kill()
            c.wait()


def choose_workers(results):
    """Fewest processes within 5% of the best measured throughput."""
    valid = [r for r in results if r["steps_per_sec"] > 0]  # also drops NaN
    if not valid:
        raise CampaignStop("the GPU benchmark produced no valid measurement")
    best = max(r["steps_per_sec"] for r in valid)
    near = [r for r in valid if r["steps_per_sec"] >= 0.95 * best]
    return min(near, key=lambda r: (r["workers"], -r["steps_per_sec"]))


def machine(device):
    import torch

    gpu = torch.cuda.get_device_name(device) if device.startswith("cuda") else "cpu"
    return {"gpu": gpu, "cpus": os.cpu_count()}


class Campaign:
    def __init__(self, root, data=None, plan="main"):
        self.plan = plan
        self.root = Path(root)
        self.data = Path(data) if data else None
        self.workers, self.mps = 1, False
        self.commit = upstream_commit()
        self.attempts_path = self.root / "attempts.json"
        self.attempts = read_json(self.attempts_path, {}) or {}

    # -- configs ---------------------------------------------------------
    def config_path(self, stage, config, grid):
        if grid in (None, FIXED):
            return PKG / "configs" / f"{config}.json"
        return self.root / "configs" / f"{config}.json"

    def grid_outputs(self, grid):
        return [self.root / grid, *sorted(self.root.glob(f"{grid}_ext/*"))]

    def foreign_plan(self, stage, config):
        """Jobs of a grid that was run from another commit, else None."""
        plan = read_json(self.root / stage / "plan.json")
        if not plan:
            return None
        current = planned_jobs(PKG / "configs" / f"{config}.json", self.commit)
        ids = {j["run_id"] for j in current}
        if not ids.isdisjoint(j["run_id"] for j in plan["runs"]):
            return None
        return plan["runs"], len(current)

    def adopted(self, stage, config):
        """A finished grid from another commit is reused: only its LRs are read."""
        foreign = self.foreign_plan(stage, config)
        if foreign is None:
            return False
        jobs, expected = foreign
        done = [
            read_json(self.root / stage / "runs" / j["run_id"] / "status.json", {})
            for j in jobs
        ]
        return len(jobs) == expected and all(
            d.get("status") in ("ok", "failed", "oom") for d in done
        )

    def merged_cells(self, grid):
        cells = {}
        for out in self.grid_outputs(grid):
            table, report = select(out, False)
            for row in report:
                cell = cells.setdefault(row["cell"], {"grid": set(), "best": None})
                cell["grid"] |= set(row.get("grid", []))
                if row["cell"] in table:
                    key = (row["val_acc"], -row["val_pair_loss"], row["lr"])
                    cell["best"] = max(filter(None, (cell["best"], key)))
        return cells

    def edge_cells(self, grid):
        cells = self.merged_cells(grid)
        dead = [c for c, v in cells.items() if v["best"] is None]
        if dead:
            raise CampaignStop(f"{grid}: no finished run for {dead}")
        edges = {}
        for cell, v in cells.items():
            lr = v["best"][2]
            if lr >= max(v["grid"]):
                edges[cell] = [lr * 3, lr * 10]
            elif lr <= min(v["grid"]):
                edges[cell] = [lr / 10, lr / 3]
        return edges

    def resolve_learning_rates(self, config, grid):
        target = self.root / "configs" / f"{config}.json"
        if target.exists():
            return target
        table = {c: v["best"][2] for c, v in self.merged_cells(grid).items()}
        value = json.loads((PKG / "configs" / f"{config}.json").read_text())
        value["lr_table"] = {
            f"{m}@{d}": table[f"{m}@{d}"]
            for m in value["methods"]
            for d in value["depths"]
        }
        write_json(target, value)
        print(f"[lr] {config}: {value['lr_table']}")
        return target

    def tune(self, device, force=False):
        """Measure how many jobs this GPU should run at once; cached per machine."""
        path, here = self.root / "bench.json", machine(device)
        saved = read_json(path)
        if force or not saved or saved["machine"] != here:
            print(f"[bench] {here}", flush=True)
            results = []
            for mps in (False, True):
                if mps and not start_mps():
                    print("  MPS is not available")
                    break
                for count in (1, 4, 8, 12, 16):
                    if count > 2 * here["cpus"]:
                        break
                    rate = throughput(count, mps, device)
                    results.append(dict(workers=count, mps=mps, steps_per_sec=rate))
                    label = "with MPS" if mps else "without MPS"
                    print(f"  {count:2} jobs {label}: {rate:.0f} steps/s", flush=True)
            saved = {"machine": here, "best": choose_workers(results)}
            saved["results"] = [r for r in results if r["steps_per_sec"] > 0]
            write_json(path, saved)
        best = saved["best"]
        self.workers, self.mps = best["workers"], best["mps"]
        if self.mps and not start_mps():
            self.mps = False
        print(f"[bench] {self.workers} jobs at once, MPS {'on' if self.mps else 'off'}")

    # -- execution -------------------------------------------------------
    def execute(self, config_path, out, deadline, by_seed):
        """Run pending jobs. Returns True when every job of the stage is terminal."""
        jobs = planned_jobs(config_path, self.commit)
        dataset = json.loads(Path(config_path).read_text())["dataset"]
        clear_dead_locks(out, boot_time())
        seeds = sorted({j["seed"] for j in jobs}) if by_seed else [None]
        try:
            for seed in seeds:
                for _ in range(MAX_ATTEMPTS):
                    batch = [
                        j
                        for j in jobs
                        if seed in (None, j["seed"])
                        and job_state(out, j, self.attempts) == "pending"
                    ]
                    if not batch:
                        break
                    hours = (deadline - time.time()) / 3600
                    if hours < 0.1:
                        return False
                    self.launch(config_path, out, dataset, batch, hours)
        finally:
            # A filtered run rewrites plan.json; restore the full plan, because
            # learning-rate selection reads the grid from it.
            plan_quietly(config_path, out)
        return all(job_state(out, j, self.attempts) != "pending" for j in jobs)

    def launch(self, config_path, out, dataset, batch, hours):
        Path(out).mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-m", "credit_coordination.experiments", "run"]
        command += ["--config", str(config_path), "--out", str(out)]
        command += ["--data-root", str(self.data / dataset), "--resume"]
        command += ["--device", self.device, "--max-hours", f"{hours:.3f}"]
        workers = min(self.workers, len(batch))
        blocks = [j["depth"] for j in batch if j.get("architecture")]
        if blocks:  # convolutional activations, not the CPU, are the limit
            workers = min(workers, max(1, 32 // max(blocks)))
        command += ["--workers", str(workers), "--share-device"]
        command += ["--only-runs", ",".join(j["run_id"] for j in batch)]
        label = Path(out).relative_to(self.root).as_posix()
        print(f"[{label}] {len(batch)} jobs, {workers} at once, {hours:.1f} h left", flush=True)
        began, shown = time.time(), 0
        with (Path(out) / "campaign.log").open("a", encoding="utf-8") as log:
            child = subprocess.Popen(
                command,
                cwd=PKG,
                env=worker_environment(self.mps),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                while child.poll() is None:
                    time.sleep(self.poll_seconds)
                    done = sum(job_state(out, j, {}) == "ok" for j in batch)
                    if done != shown:
                        shown = done
                        minutes = (time.time() - began) / 60
                        print(f"  {done}/{len(batch)} ok, {minutes:.0f} min", flush=True)
            except BaseException:
                # Stop the workers too, or they would keep the GPU and their locks.
                if hasattr(os, "killpg"):
                    os.killpg(child.pid, signal.SIGKILL)
                else:
                    child.terminate()
                child.wait()
                raise
        if child.returncode:
            raise CampaignStop(f"runner failed; see {Path(out) / 'campaign.log'}")
        for job in batch:
            status = read_json(Path(out) / "runs" / job["run_id"] / "status.json", {})
            if status.get("status") in ("failed", "oom"):
                rid = job["run_id"]
                self.attempts[rid] = self.attempts.get(rid, 0) + 1
                print(f"  {rid} {status['status']}: {str(status.get('error'))[:160]}")
        write_json(self.attempts_path, self.attempts)

    def extend_grid(self, stage, config, deadline):
        # Finish extensions started earlier: their planned rates already count as
        # part of the grid, so an unfinished one would hide the edge.
        prefix = f"{stage}_ext_"
        for path in sorted((self.root / "configs").glob(f"{prefix}*.json")):
            out = self.root / f"{stage}_ext" / path.stem[len(prefix) :]
            if not self.execute(path, out, deadline, by_seed=False):
                return False
        for cell, rates in self.edge_cells(stage).items():
            out = self.root / f"{stage}_ext" / cell.replace("@", "_L")
            path = self.root / "configs" / f"{stage}_ext_{cell.replace('@', '_L')}.json"
            if not path.exists():
                method, depth = cell.split("@")
                value = json.loads((PKG / "configs" / f"{config}.json").read_text())
                value.update(methods=[method], depths=[int(depth)], lr_grid=rates)
                write_json(path, value)
                print(f"[{stage}] best LR of {cell} is at the grid edge; adding {rates}")
            if not self.execute(path, out, deadline, by_seed=False):
                return False
        left = self.edge_cells(stage)
        # A cell that was extended is stopped by the new, wider grid.
        if left:
            raise GridEdge(
                f"{stage}: still at the edge after one extension: {sorted(left)}. "
                "Decide with the spec (FORMULATION 7) before continuing."
            )
        return True

    def run(self, max_hours, until=None, device="cuda:0", poll_seconds=30):
        self.device, self.poll_seconds = device, poll_seconds
        self.check_commit()
        deadline = time.time() + max_hours * 3600
        stopped = {}
        for stage, config, grid in PLANS[self.plan]:
            out = self.root / stage
            if grid in stopped:
                print(f"[{stage}] skipped: its grid {grid} stopped", flush=True)
                continue
            if grid is None:
                if not self.adopted(stage, config):
                    self.refuse_mixed_grid(stage, config)
                    path = self.config_path(stage, config, grid)
                    if not self.execute(path, out, deadline, by_seed=False):
                        return self.pause(stage)
                try:
                    finished = self.extend_grid(stage, config, deadline)
                except GridEdge as stop:
                    if self.plan == "main":
                        raise
                    stopped[stage] = str(stop)
                    print(f"STOP for this family only: {stop}", flush=True)
                    continue
                if not finished:
                    return self.pause(stage)
            else:
                path = (
                    self.config_path(stage, config, grid)
                    if grid == FIXED
                    else self.resolve_learning_rates(config, grid)
                )
                # One seed of these plans is too few jobs to fill a GPU.
                by_seed = self.plan not in ("deep", "place", "night")
                if not self.execute(path, out, deadline, by_seed=by_seed):
                    return self.pause(stage)
            print(f"[{stage}] complete", flush=True)
            if stage == until:
                break
        return True

    def pause(self, stage):
        print(f"Time budget used during {stage}. Run the same command to continue.")
        return False

    def check_commit(self):
        path = self.root / "campaign.json"
        saved = read_json(path)
        if saved is None:
            write_json(path, {"commit": self.commit})
        elif saved["commit"] != self.commit:
            raise CampaignStop(
                f"campaign started at {saved['commit'][:7]} but the code is at "
                f"{self.commit[:7]}. Run ids depend on the commit: check out the "
                "first one, or use a new --root."
            )

    def refuse_mixed_grid(self, stage, config):
        if self.foreign_plan(stage, config) is not None:
            raise CampaignStop(
                f"{stage} was started from another commit and is unfinished. "
                "Finish it there, or move that folder away to start again."
            )

    # -- reporting -------------------------------------------------------
    def status(self):
        costs = epoch_seconds(self.root)
        saved = read_json(self.root / "bench.json")
        workers = saved["best"]["workers"] if saved else self.workers
        print("seconds per epoch by depth:", {d: round(v, 1) for d, v in costs.items()})
        total = 0.0
        print(f"{'stage':18}{'ok':>5}{'failed':>8}{'left':>6}{'hours left':>12}")
        for stage, config, grid in PLANS[self.plan]:
            path = self.config_path(stage, config, grid)
            out = self.root / stage
            if path.exists():
                jobs = planned_jobs(path, self.commit)
                if grid is None and self.adopted(stage, config):
                    jobs = read_json(out / "plan.json")["runs"]
            else:  # learning rates not selected yet: count jobs only
                value = json.loads((PKG / "configs" / f"{config}.json").read_text())
                value.pop("lr_table", None)
                jobs = [{**j, "run_id": "unselected"} for j in make_jobs(value)]
            states = [job_state(out, j, self.attempts) for j in jobs]
            left = [j for j, s in zip(jobs, states) if s == "pending"]
            hours = None
            if not any(j.get("architecture") for j in left):
                parts = [predict_seconds(costs, j["depth"]) for j in left]
                if None not in parts:
                    hours = sum(p * j["epochs"] for p, j in zip(parts, left))
                    hours /= 3600 * workers
                    total += hours
            shown = "?" if hours is None else f"{hours:.1f}"
            print(
                f"{stage:18}{states.count('ok'):>5}{states.count('failed'):>8}"
                f"{len(left):>6}{shown:>12}"
            )
        print(f"measured part of the remaining work: {total:.1f} hours with {workers} jobs at once")


def plan_quietly(config_path, out):
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        plan_jobs(config_path, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("run", "status", "bench"))
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--max-hours", type=float, default=5.0)
    ap.add_argument("--plan", choices=sorted(PLANS), default="main")
    ap.add_argument("--until", choices=[s[0] for p in PLANS.values() for s in p])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", default="auto", help="jobs at once, or auto")
    a = ap.parse_args()
    a.root = a.root.resolve()
    a.data = a.data.resolve() if a.data else None
    os.chdir(PKG)  # the commit is read from the working directory
    campaign = Campaign(a.root, a.data, a.plan)
    if a.command == "status":
        campaign.status()
        return
    if a.command == "run" and a.data is None:
        ap.error("run needs --data")
    try:
        if a.command == "bench" or a.workers == "auto":
            campaign.tune(a.device, force=a.command == "bench")
        else:
            campaign.workers = int(a.workers)
        if a.command == "bench":
            return
        campaign.run(a.max_hours, a.until, a.device)
    except CampaignStop as stop:
        sys.exit(f"STOP: {stop}")


if __name__ == "__main__":
    main()
