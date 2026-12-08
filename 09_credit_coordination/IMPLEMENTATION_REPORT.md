# Implementation report — Credit Coordination

## Status

The package implements a runnable, tested theory-aligned residual-MLP pipeline and CPU verification. The frozen equations were kept unchanged. It is **not a complete reproduction of every requested campaign item**: no native upstream adapter or real CIFAR/CUDA campaign was run, and the remaining adapters and analyses below are explicit blockers to the full paper campaign. The report does not present planned jobs or synthetic smoke values as CIFAR results.

## Source audit and upstream inventory

- Upstream repository: `https://github.com/Zhaoxian-Wu/ffa-theory`; remote `origin` was read-only during this task. Initial worktree was clean.
- Upstream commit at implementation start: `acb343c5b53149ca790b397b68433c18468f000e`.
- The clone has no `LICENSE`, `LICENSE.md`, `COPYING`, or equivalent file. The Kaggle ZIP is patch-only and contains no upstream source. This is a conservative distribution choice; permission status remains unresolved.
- Groups 04, 05, and 07 contain relative symlinks to `03_cifar10_unified_benchmark/common.py` and related modules. They remain untouched. The extracted package has no dependency on these links.
- Audited but did not import into the new implementation: `03_cifar10_unified_benchmark/run_benchmark.py`, `common.py`, `algos/strict_local_ffa.py`, `algos/vanilla_ffa.py`; `07_cifar10_rank_trajectories/measure_bp_strict_local_ffa_gamma.py` and its training trajectory script; `02_cifar10_resnet_image_classification/{data.py,train.py}`.
- Upstream `07` computes the uncentered signal sample Gram as `signals @ signals.T`, then uses `tr(K)^2 / ||K||_F^2`. The extension implements that convention in `diagnostics.effective_rank` and has an explicit numerical equivalence test. No upstream model, loader, optimizer, baseline or training entry point is reused yet. Native CNN3/6/9 and ResNet adapters are still required before E7.
- Upstream CPU CLI preflight: `python run_benchmark.py --help` passed. A training baseline was not run because no local CIFAR-10 data was supplied; the local environment has no CUDA GPU.

## Implemented model and conventions

`credit_coordination.models.TheoryResidualMLP` is a **new theory-aligned adaptation**, not a native-upstream reproduction. A fixed-width state starts with an image stem plus label embedding; stem and embedding are excluded from analyzed parameter blocks and remain fixed. Each analyzed block is one disjoint bias-free linear weight under affine-free LayerNorm and GELU, with the frozen `1/L` residual scale and a fixed positive LN stabilizer. Goodness is the sum of squared state activations. Ranking local objectives use the specified `2/B * softplus(-m/2)` scaling; aggregate task is that same objective on the mean layer margin. Threshold FFA uses its separate positive/negative softplus threshold loss (threshold 2 by default); its coordination task is still explicitly labeled as the common aggregate-ranking diagnostic. Candidate inference scores the mean goodness over all labels in chunks and predicts by argmax.

`balance.balance_from_gradients` implements the float64-reduced matrix-free B/Q/V/X identity, raw and O-normalized terms, CUE validity, terminal residual, signed layer increments and parameter-space suffix norms. `diagnostics.aggregate_diagnostics` uses evaluation mode, verifies full/detached output equality, computes full-chain task gradients, detached local gradients, direct task residual gradients (without an extra L factor), actual BP gradients when selected, and uncentered sample-Gram activation error ranks. The exact production blockwise goodness Gram is currently opt-out with an explicit per-layer reason; exact tiny-case Gram code exists and is exercised by V1.

## Requirement map

| Requirement | Implementation / status |
|---|---|
| RQ1 / matrix-free parameter balance | Implemented for the ordered equal-width theory MLP and tested on synthetic tiny chains. It is parameter-space accounting, not a transported-metric certificate. |
| RQ2 / exact circle | V1 autograd construction at all specified depths; CSV/JSON and PDF/SVG/PNG log-log plot. Linear label-conditioned branch only, as required. |
| RQ2 / ELC and practical depth trend | Uncentered error-signal effective rank is included in theory-MLP diagnostic rows for Ranking FFA, Threshold FFA and actual aggregate BP. The CIFAR depth campaign and seed analysis have not run. |
| RQ3 / homogeneous and continuous profiles | V3 checks 2,000 finite profiles, three smooth-profile quadrature comparisons and rank-one rotation witnesses under three positive schedules. These checks do not prove universal claims or finite-schedule impossibility. |
| E1 exact theorem | Circle and synthetic verification implemented; V2 checks own-block gradients, frozen-residual suffix derivatives, balance, sample-Gram equivalence, depth one and a directional finite difference. Full dense `P/B/Phi/M` reference decomposition and the broader requested random affine-free-LN/GELU reference suite remain unimplemented. |
| E2 depth scaling | Config and runner exist for L=4,8,16,32,64; no CIFAR training runs completed. Pilot config plans 18 runs. Core config plans 75 runs. |
| E3 balance trajectories | Credit and layer CSV traces are emitted during implemented theory-MLP runs; no CIFAR trajectories have run. |
| E4 matched-norm/HVP | Not implemented. |
| E5 spectral intervention | Not implemented; upstream intervention code was audited but not adapted. |
| E6 locality/CNN12 | Not implemented. |
| E7 native CNN/ResNet | Not implemented. Upstream CLI help was checked, but no native baseline training or comparison occurred. |
| E8 external validity | Not implemented. |
| Training/checkpoint/resume | Atomic epoch checkpoints include model, SGD state, epoch/step, Python/NumPy/Torch/CUDA RNG state, loader generator state and config hash. Exact interrupted-vs-uninterrupted CPU smoke test passes. Max-hours stops at epoch boundaries and reserves 2 minutes. OOM status is retained; training batch size is never changed automatically. |
| Kaggle | Notebook, patch-only ZIP creator, fresh-extraction verifier, `/kaggle/input` CIFAR requirement, `/kaggle/working` outputs, CUDA guard and result archive/report flow are present. Fresh-extraction check is reported below. |
| Reporting | Circle figures and compact balance/validation plots plus CSV/LaTeX-compatible data exist. Required seed-level confidence intervals, exponent analysis, matched-step curves, intervention figures and native cost table are not implemented yet. |

Native upstream training files were not modified. Diagnostics are opt-in in the new runner; the upstream behavior is unchanged because no upstream source was edited.

## Verification results

Environment: Python 3.11.9, PyTorch 2.13.0+cpu, torchvision 0.28.0+cpu, CUDA unavailable. No CIFAR-10 dataset root was supplied. GPU and dataset-dependent checks were not run.

- `python -m pytest -q tests` — **8 passed, 0 failed**. Includes V1 spot-check, V2/V3, zero denominator and negative CUE, uncentered Gram equivalence, state/mode/RNG preservation, training-invariance across inserted diagnostics, and interrupted-vs-uninterrupted epoch-boundary resume.
- `python -m credit_coordination.verification --device cpu --dtype float64 --out results/verification` — **V1 PASS** (9 depths; max formula error `2.886579864025407e-15`), **V2 PASS** (scaled balance error `2.1273048202408906e-16`; ELC convention error `0`; depth-one variation `0`), **V3 PASS** (2,000 profiles; smooth-profile quadrature max error `2.04e-6`; rotating rank-one minimum derivative eigenvalue approximately `-1`). Raw outputs are `results/verification/circle.csv`, `circle.json`, `circle_cue.{pdf,svg,png}` plus command stdout when generated for handoff.
- `python -m credit_coordination.experiments plan --config configs/pilot.json --out results/pilot` — **18 planned**, none executed. The core manifest contains **75 planned**, none executed.
- `python -m credit_coordination.experiments run --config configs/smoke.json --device cpu --out results/smoke_final` — **3/3 synthetic smoke runs status=ok** (Ranking FFA, Threshold FFA, aggregate BP; one epoch, L=2, seed 0). Measured wall time was 0.078, 0.047 and 0.047 seconds on this CPU for the three runs. CSV, status, config, environment and checkpoint artifacts are in `results/smoke_final`. These are pipeline checks, not experimental results.
- During implementation, an early threshold-diagnostic smoke exposed an activation-graph endpoint mismatch. The adapter was corrected to take local threshold signals from detached block outputs; final synthetic smoke is 3/3 successful. No failed attempt is counted as a completed experiment.
- `python -m credit_coordination.reporting --input results/smoke_final --out results/smoke_final/report --archive` — completed and emitted CSV summaries, compact plots and `results/smoke_final/credit_results_smoke_final.zip`.
- CUDA guard check: requesting `--device cuda` exited with `CUDA requested but unavailable; refusing silent CPU fallback`. Therefore **GPU smoke: NOT RUN**.
- `configs/gpu_smoke.json` defines the CIFAR GPU smoke matrix (L=4/32 × three theory-aligned methods × seed 0 × 3 epochs); it remains unexecuted because CUDA and a local CIFAR-10 dataset are unavailable. The requested native CNN smoke is pending the unimplemented native adapter.
- `python run_benchmark.py --help` in `03_cifar10_unified_benchmark` — passed. Upstream training itself was not run (no data supplied).
- Local raw verification output is produced by the final command sequence in the quick start; files are stored under `results/`. Package extraction check and its exact stdout are in `results/package_verification.txt` after the final packaging step.

## Known limits and blockers

1. The defining data-dependent GPU gate is pending: attach CIFAR-10 and run the Kaggle GPU smoke for L=4/32 and all three methods before starting the 18-run pilot. This local machine cannot execute it.
2. No native upstream adapter exists yet, so the required native CNN smoke and E7 reproduction are pending. No upstream baseline behavior has been altered.
3. The full dense transport reference (explicit `P_j`, `B_j`, `Phi_j`, `M_j`, `a_j`, `e_j`, `S_j`), random invertible-residual cases, stochastic BN/dropout determinism, and shape-changing adapter checks are not complete. V2 is a useful independent derivative/balance check, not the entirety of that requested suite.
4. Production exact goodness-Gram conditioning, matched-norm finite-step/HVP interventions, spectral/locality controls, real CIFAR report statistics, seed-clustered uncertainty, empirical exponent analysis and manuscript-ready result tables are pending.
5. The continuous-depth criterion and homogeneous lower bound are not “proved” by the finite checks. The rotating-range obstruction is mathematical; three numerical schedules only demonstrate its geometry in selected examples.
6. This MLP’s stem/label embedding are fixed and excluded from the blocks. Its CIFAR extension is not a reproduction of the upstream CNN recipes. The current `--max-hours` stop is epoch-boundary safe but may exceed the limit by the duration of the current epoch plus cleanup.

## Package and launch

Source files are under `09_credit_coordination/`. The package is patch-only because the upstream clone has no license file. The notebook `notebooks/kaggle_experiments.ipynb` now clones `https://github.com/ducnguyenhuu26/tr` directly. The optional ZIP artifact is [credit_coordination_kaggle.zip](/D:/Chubby/RL/ICML2027/ffa-theory/credit_coordination_kaggle.zip); rebuild it after source changes with `scripts/package_for_kaggle.py`. Its sidecar manifest records the upstream commit. `scripts/verify_package.py` freshly extracts the ZIP and reruns tests, `plan`, and CPU verification; the previous archive passed, and this notebook change will be reverified before handoff.

Dependencies: use the Kaggle image’s existing PyTorch/torchvision; `requirements-extra.txt` adds NumPy, Matplotlib and pytest only. No package step downloads data. The Kaggle smoke uses explicitly synthetic data; pilot/core require attached local torchvision-format CIFAR-10.

Exact commands from the repository root:

```powershell
python 09_credit_coordination/scripts/package_for_kaggle.py --out credit_coordination_kaggle.zip
python 09_credit_coordination/scripts/verify_package.py --zip credit_coordination_kaggle.zip
```

From the extracted package directory on Kaggle:

```bash
python -m pytest -q tests
python -m credit_coordination.verification --device cpu --dtype float64 --out /kaggle/working/credit_results/verification
python -m credit_coordination.experiments plan --config configs/smoke.json --out /kaggle/working/credit_results/smoke
python -m credit_coordination.experiments run --config configs/smoke.json --device cuda --out /kaggle/working/credit_results/smoke
python -m credit_coordination.experiments plan --config configs/gpu_smoke.json --out /kaggle/working/credit_results/gpu_smoke
python -m credit_coordination.experiments run --config configs/gpu_smoke.json --device cuda --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/gpu_smoke
python -m credit_coordination.experiments plan --config configs/pilot.json --out /kaggle/working/credit_results/pilot
python -m credit_coordination.experiments run --config configs/pilot.json --device cuda --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/pilot --max-hours 8 --resume
python -m credit_coordination.experiments plan --config configs/paper_core.json --out /kaggle/working/credit_results/core
python -m credit_coordination.experiments run --config configs/paper_core.json --device cuda --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/core --max-hours 8 --resume --seeds 0,1 --depths 4,32
python -m credit_coordination.reporting --input /kaggle/working/credit_results --out /kaggle/working/credit_results/report --archive
```

Change `--seeds`/`--depths` or omit them to execute the full manifest. Do not start the full core manifest until pilot runtime/memory, validation-based settings, and GPU smoke are reviewed.
