# Credit Coordination experiment package

This is a patch-only analysis extension for the frozen theory. It adds an equal-width residual MLP adaptation with affine-free LayerNorm, GELU, explicit label-conditioned examples and summed squared-activation goodness. Native upstream training files are unchanged. The source clone has no license file, so this package does not bundle or depend on upstream source.

## Local CPU verification

From this directory:

```bash
python -m pip install -r requirements-extra.txt
python -m pytest -q tests
python -m credit_coordination.verification --device cpu --dtype float64 --out results/verification
python -m credit_coordination.experiments plan --config configs/smoke.json --out results/smoke
python -m credit_coordination.experiments run --config configs/smoke.json --device cpu --out results/smoke
python -m credit_coordination.reporting --input results/smoke --out results/smoke/report --archive
```

The synthetic dataset is an explicit smoke-only fixture; experiment configs never fall back to it. CIFAR-10 requires an already attached/extracted local dataset and never downloads implicitly. Current CIFAR support expects the standard torchvision CIFAR-10 directory/batch format.

## Kaggle

The Kaggle notebook clones the public patch-only repository directly (enable Internet for the clone step). Alternatively, create the private patch-only ZIP from the repository root and attach it as a Kaggle input:

```bash
python 09_credit_coordination/scripts/package_for_kaggle.py --out credit_coordination_kaggle.zip
```

Enable one CUDA GPU and attach CIFAR-10 input data. The notebook `notebooks/kaggle_experiments.ipynb` inspects the Kaggle image, clones this repository, runs CPU verification, executes synthetic and CIFAR GPU smoke checks, plans the selected profile, reports results and creates a result archive. It does not install/reinstall PyTorch or download data. Its default profile is `smoke`; review preflight output before changing it to `pilot`.

Equivalent commands after extraction into `/kaggle/working/credit-coordination/09_credit_coordination`:

```bash
python -m pytest -q tests
python -m credit_coordination.verification --device cpu --dtype float64 --out /kaggle/working/credit_results/verification
python -m credit_coordination.experiments plan --config configs/smoke.json --out /kaggle/working/credit_results
python -m credit_coordination.experiments run --config configs/smoke.json --device cuda --out /kaggle/working/credit_results
python -m credit_coordination.experiments plan --config configs/gpu_smoke.json --out /kaggle/working/credit_results/gpu_smoke
python -m credit_coordination.experiments run --config configs/gpu_smoke.json --device cuda --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/gpu_smoke
python -m credit_coordination.experiments run --config configs/pilot.json --device cuda --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results --max-hours 8 --resume
python -m credit_coordination.experiments run --config configs/paper_core.json --device cuda --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results --max-hours 8 --resume
python -m credit_coordination.reporting --input /kaggle/working/credit_results --out /kaggle/working/credit_results/report --archive
```

`--seeds 0,1` and `--depths 4,32` restrict the manifest. Use the same output root/config to resume epoch-boundary checkpoints. `--max-hours` reserves two minutes for checkpoint and cleanup. CUDA requests fail instead of silently using CPU. `configs/lr_sensitivity.json` compares fixed and depth-scaled learning rates; `configs/interventions.json` enables matched-norm, directional-curvature, selected-batch goodness-Gram, and metric-weight controls. Full campaign runs are never launched by packaging or verification.

## Scope

V1–V3 CPU checks and the synthetic training smoke are implemented. The new theory-aligned MLP is an analysis adaptation, not a reproduction of upstream CNN3/6/9 or ResNet. Native CNN/ResNet adapters, spectral/locality controls, and real CIFAR campaign results remain outstanding and are itemized in `IMPLEMENTATION_REPORT.md`. Do not interpret results from the smoke fixture as model performance evidence.
