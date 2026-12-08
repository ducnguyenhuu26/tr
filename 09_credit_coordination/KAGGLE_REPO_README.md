# Credit Coordination in Forward-Forward Learning

Patch-only research implementation for **The Price of Discoordination: A Geometric Theory of Deep Local Learning**. The frozen research questions and mathematical framework are unchanged. This repository contains `09_credit_coordination`, not a copy of the upstream `ffa-theory` code; the upstream clone has no license file. The residual MLP is a theory-aligned adaptation, not a native CNN/ResNet reproduction.

## Kaggle GPU preflight

1. Create a Kaggle notebook from [`09_credit_coordination/notebooks/kaggle_experiments.ipynb`](09_credit_coordination/notebooks/kaggle_experiments.ipynb).
2. Enable Internet for the clone cell and enable a GPU accelerator.
3. Attach CIFAR-10 in torchvision format; set `DATA_ROOT` to its directory.
4. Run CPU verification, synthetic GPU smoke, then the L=4/32 CIFAR GPU smoke. Review every run status.
5. Plan and run the LR sensitivity profile before the pilot. Do not start the 75-run core until the preflight results have been reviewed.

From `/kaggle/working/credit-coordination/09_credit_coordination`:

```bash
python -m pip install -r requirements-extra.txt
nvidia-smi
python -c "import torch, torchvision; assert torch.cuda.is_available(), 'Enable a Kaggle GPU'; print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0), torch.cuda.mem_get_info())"
python -m pytest -q tests
python -m credit_coordination.verification --device cpu --dtype float64 --out /kaggle/working/credit_results/verification
python -m credit_coordination.experiments run --config configs/smoke.json --device cuda --out /kaggle/working/credit_results/smoke
python -m credit_coordination.experiments plan --config configs/gpu_smoke.json --out /kaggle/working/credit_results/gpu_smoke
python -m credit_coordination.experiments run --config configs/gpu_smoke.json --device cuda --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/gpu_smoke
python -m credit_coordination.experiments plan --config configs/lr_sensitivity.json --out /kaggle/working/credit_results/lr_sensitivity
python -m credit_coordination.experiments run --config configs/lr_sensitivity.json --device cuda --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/lr_sensitivity --max-hours 8 --resume
```

Native upstream CNN/ResNet comparisons and spectral/locality interventions remain outstanding. Matched-norm steps, directional curvature, selected-batch goodness Grams, and bounded metric interventions are implemented for this adaptation. Smoke results are pipeline checks, not research findings.

## Local CPU checks

```bash
cd 09_credit_coordination
python -m pip install -r requirements-extra.txt
python -m pytest -q tests
python -m credit_coordination.verification --device cpu --dtype float64 --out results/verification
python -m credit_coordination.experiments run --config configs/smoke.json --device cpu --out results/smoke
python -m credit_coordination.experiments run --config configs/intervention_smoke.json --device cpu --out results/intervention_smoke
```

See [`09_credit_coordination/README.md`](09_credit_coordination/README.md) and [`09_credit_coordination/IMPLEMENTATION_REPORT.md`](09_credit_coordination/IMPLEMENTATION_REPORT.md) for verified results and remaining limitations.
