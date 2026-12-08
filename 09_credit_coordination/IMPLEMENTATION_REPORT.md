# Implementation report — Credit Coordination

## Status

The mandatory pre-experiment correction pass is implemented in this package. The frozen research questions, objectives, and mathematical framework were not redesigned. The 75-run paper campaign was not launched. CPU verification and synthetic pipeline checks pass; CIFAR/CUDA execution remains a Kaggle preflight task.

This package is a patch-only theory-aligned residual-MLP adaptation. The upstream repository has no license file, so no upstream implementation is copied into this package. The native CNN/ResNet comparisons and the spectral/locality studies remain separate blockers to a full upstream reproduction.

## Implemented corrections and experimental components

- Validation diagnostics use a fixed, class-stratified validation batch with all ten classes represented. `diagnostic_samples.json` saves sample IDs, positive labels, and uniformly sampled incorrect labels. Candidate accuracy is evaluated across the complete validation split every epoch. Epoch zero is persisted before training.
- Strict local gradient isolation detaches the same source in both residual skip and residual branch. A regression test checks downstream local losses have no gradients in preceding blocks.
- The primary residual branch is `GELU(LayerNorm(Wx))`. The alternative `GELU(W LayerNorm(x))` is explicitly named `pre_linear` in configuration and resolved run metadata.
- Label embeddings start with a controlled row norm and remain fixed at that norm during initialization calibration. The data stem is calibrated to the declared initial mean goodness. Threshold FFA calibrates its goodness threshold at epoch zero. `configs/lr_sensitivity.json` declares fixed versus depth-scaled learning rates at depths 4 and 32.
- Incorrect labels are sampled uniformly from the other classes. Validation negative labels are fixed per run and separate from training draws.
- CUDA initialization resolves both `cuda` and `cuda:N`, selects the resolved index, and resets peak memory tracking at each run. CUDA RNG state is stored/restored with device-count checks. Resume loads the checkpoint on CPU before model/optimizer/RNG restoration; a CUDA-indexed interrupted/resumed regression runs automatically when pytest has a real CUDA runtime. Per-epoch CSV writes use temp-file replacement and deduplicate by run/epoch; checkpoints contain model, optimizer, step, epoch, RNG states, and a hash of the complete behavior configuration. The reporting archive includes checkpoint files.
- Synthetic smoke and the CIFAR GPU smoke profile propagate failed, OOM, and pending run statuses as process failures. Smoke, pilot, and tuning do not load/evaluate the official test set.
- The independent dense reference constructs per-sample Jacobians and `P`, `B`, and `Phi`, verifies `P Phi = B`, compares autograd gradients, and checks each `D/O/B/Q/V/X` balance term. V3 checks the homogeneous lower bound `1/(L+1)` on its finite profile set.
- Zero/nonfinite ELC is marked undefined with a reason. Missing diagnostic metrics remain null/NaN in stored and reported outputs rather than being replaced with zero.
- Added matched-norm oracle steps with local-direction fallback for zero task-gradient blocks, directional HVP curvature, selected-batch exact goodness-score Jacobian Grams, and metric interventions rescaled to preserve the actual global update-direction norm. `configs/interventions.json` enables matched-norm, curvature, and metric controls.
- Initialization-goodness and threshold calibration use a deterministic stratified batch from the training split. Diagnostics continue to use a separate fixed validation batch. Resolved metadata saves both sample sets.
- Run IDs and checkpoint hashes include behavior-changing configuration, preventing pilot/intervention and budget/LR collisions. Seed statistics group by full resolved experiment identity, exclude incomplete runs, and deduplicate repeated runs by seed before bootstrap aggregation.
- Every preflight diagnostic checks the configured scaled balance-error tolerance (default `1e-7`) before the run can finish as `ok`.

## Verification results

Environment: Python 3.11.9, PyTorch 2.13.0+cpu, torchvision 0.28.0+cpu. CUDA is unavailable locally; no CIFAR-10 directory was attached.

- `python -m pytest -q` — **21 passed, 1 skipped, 0 failed** (9.46 s). The skipped test is the CUDA indexed-checkpoint interrupted/resume test; the local runtime is CPU-only. It will execute on an available Kaggle GPU. Tests cover device parsing and peak reset, CPU checkpoint loading, train/validation calibration separation, configuration-sensitive run identity, strict synthetic/CIFAR smoke failures, tolerance enforcement, zero-task-gradient oracle fallback, update-norm preservation, complete-config seed reporting, and earlier P0/V1–V3 checks.
- `python -m credit_coordination.verification --device cpu --dtype float64 --out results/final_preflight_verification` — V1 **PASS**, 9 cases, maximum formula error `2.8866e-15`; V2 **PASS**, scaled balance error `2.1273e-16`, finite-difference relative error `6.4331e-10`; dense transport reference **PASS**, gradient error `5.2042e-18`, `P Phi = B` maximum error `5.5511e-17`, and every individual balance-term error below `6.51e-19`; V3 **PASS**, 2,000 finite profiles and lower-bound check `1/(L+1)`. Smooth-profile quadrature maximum absolute error was `2.04e-6`. The finite checks are not universal proofs.
- `python -m credit_coordination.experiments run --config configs/smoke.json --device cpu --out results/final_preflight_smoke` — **3/3 runs status=ok** (Ranking FFA, Threshold FFA, aggregate BP), with epoch 0 and 1 saved, complete validation evaluated, and official test evaluation false.
- `python -m credit_coordination.experiments run --config configs/intervention_smoke.json --device cpu --out results/final_preflight_intervention_smoke` — **1/1 run status=ok**. Matched-norm/HVP and metric-intervention rows were emitted at epoch 0 and 1.
- The interrupted-versus-uninterrupted CPU run test produced identical model parameters and step count after resume. Its CSV has exactly epochs 0–3 once each.
- GPU/CIFAR smoke, learning-rate sensitivity execution, pilot, and the 75-run campaign were **not run** because this host has no CUDA device and no CIFAR-10 data. No research results are inferred from synthetic smoke metrics.

Verification artifacts and synthetic smoke outputs are under `results/`. Run outputs are test fixtures, not CIFAR findings.

## Remaining blockers and limitations

1. Run the Kaggle GPU preflight below with an attached CIFAR-10 input. Check the GPU smoke statuses and memory/runtime before starting the pilot.
2. The `lr_sensitivity.json` profile is implemented but still needs execution on GPU/CIFAR before selecting a depth scaling for the paper campaign.
3. Native upstream CNN/ResNet adapters, spectral intervention, grouped locality/CNN12, and external-validity experiments are not implemented in this package. The current residual MLP does not claim to reproduce those upstream models.
4. The selected-batch goodness Gram is exact but quadratic in the selected score count; keep diagnostic pair counts small.
5. V3 finite-profile/quadrature checks validate the implementation and examples only. They do not prove the general mathematical claims.
6. CUDA resume is implemented and has a GPU-only regression test, but this host reports `torch.cuda.is_available() == False` (`torch 2.13.0+cpu`), so successful execution on a real GPU remains a Kaggle verification requirement.

## Kaggle GPU preflight commands

Enable a Kaggle GPU, attach CIFAR-10 in torchvision format, and set `DATA_ROOT` to its directory. After cloning the package to `/kaggle/working/credit-coordination`, run these commands from its package directory. They perform verification and the short GPU/CIFAR preflight only; they do not launch the paper campaign.

```bash
cd /kaggle/working/credit-coordination/09_credit_coordination
python -m pip install -r requirements-extra.txt
nvidia-smi
python -c "import torch, torchvision; assert torch.cuda.is_available(), 'Enable a Kaggle GPU'; print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0), torch.cuda.mem_get_info())"
python -m pytest -q tests
python -m credit_coordination.verification --device cpu --dtype float64 --out /kaggle/working/credit_results/verification
python -m credit_coordination.experiments run --config configs/smoke.json --device cuda --out /kaggle/working/credit_results/smoke
python -m pytest -q tests/test_verification.py::test_cuda_indexed_checkpoint_resume_on_actual_gpu
python -m credit_coordination.experiments plan --config configs/gpu_smoke.json --out /kaggle/working/credit_results/gpu_smoke
python -m credit_coordination.experiments run --config configs/gpu_smoke.json --device cuda --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/gpu_smoke
python -m credit_coordination.experiments plan --config configs/lr_sensitivity.json --out /kaggle/working/credit_results/lr_sensitivity
python -m credit_coordination.experiments run --config configs/lr_sensitivity.json --device cuda --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/lr_sensitivity --max-hours 8 --resume
```

Review `status_manifest.json`, per-run `status.json`, `config_resolved.json`, validation counts, and peak CUDA memory after each preflight. Do not start the 75-run core until the smoke and LR-sensitivity outputs are reviewed. To start the pilot later, first plan it and inspect `plan.json`, then run:

```bash
python -m credit_coordination.experiments plan --config configs/pilot.json --out /kaggle/working/credit_results/pilot
python -m credit_coordination.experiments run --config configs/pilot.json --device cuda --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/pilot --max-hours 8 --resume
python -m credit_coordination.reporting --input /kaggle/working/credit_results/pilot --out /kaggle/working/credit_results/pilot/report --archive
```

Package creation and clean-extraction CPU verification from the upstream repository root:

```powershell
python 09_credit_coordination/scripts/package_for_kaggle.py --out credit_coordination_kaggle.zip
python 09_credit_coordination/scripts/verify_package.py --zip credit_coordination_kaggle.zip
```
