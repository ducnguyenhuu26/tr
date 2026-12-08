# Baseline provenance and integration status

## Source trees and redistribution

| Project | Pinned revision | Source | License audit |
|---|---|---|---|
| FFA theory benchmark | `acb343c5b53149ca790b397b68433c18468f000e` | [Zhaoxian-Wu/ffa-theory](https://github.com/Zhaoxian-Wu/ffa-theory) | No license file found in the audited checkout. Kept external and runtime-fetched; not redistributed. |
| DeeperForward | `f6f5e481a5fa97f89a73c9de3049f5239117ca35` | [tobysunsun/deeperforward](https://github.com/tobysunsun/deeperforward) | No license file found in the audited checkout. Kept external and runtime-fetched; not redistributed. |
| SGR | Yang et al., ICML 2024, PMLR 235 | [paper PDF](https://raw.githubusercontent.com/mlresearch/v235/main/assets/yang24m/yang24m.pdf) | Implemented from Algorithm 1 and Eqs. (5)–(6); no unaudited third-party implementation is copied. |

`scripts/prepare_baselines.py` clones and checks the exact commits into an external destination. Existing destinations at a different revision are rejected instead of forcibly changed. The Kaggle archive contains only this patch package.

## Native FFA benchmark adapters

Source entry points audited under `03_cifar10_unified_benchmark/algos/`:

| Method | Native entry | Implemented behavior | Local smoke |
|---|---|---|---|
| Standard BP | `bp.py` | Native cross-entropy model and Adam recipe; isolated worker, CIFAR train/validation only, final model/optimizer capture. | One synthetic train and validation update, checkpoint round-trip PASS. |
| Vanilla FFA | `strict_local_ffa.py` (canonical strict-local trainer) | Detached CNN blocks, per-block local heads/optimizers, original goodness loss and inference, CIFAR train/validation only. | One synthetic update, checkpoint round-trip PASS. |
| SymBa | `symba.py` registered strict-local entry | Native symmetric softplus objective and source recipe. | One synthetic update, checkpoint round-trip PASS. |
| Layer Collaboration | `layer_collab.py` | Native detached goodness offsets and per-block objectives. | One synthetic update, checkpoint round-trip PASS. |
| LPredSim | `nokland_lpredsim.py` | Native combined prediction/similarity loss and local blocks. | One synthetic update, checkpoint round-trip PASS. |

Production adapters use the pinned upstream function rather than reimplementing the loss. The source's loader factory calls its second split `test`; the subprocess adapter replaces that loader with a deterministic validation subset and never instantiates the official test set. Training curves are saved with the `val_*` names and source `test_acc` values are interpreted as validation-only values.

Known limitations: these audited FFA training APIs do not expose epoch callback, checkpoint injection, or resume hooks. The adapter saves final state but cannot resume a native FFA run mid-epoch/epoch. `--resume` is rejected for these methods to avoid silently restarting and overwriting. Native adapter support is limited to the upstream CNN3/CNN6 architectures and CIFAR-10. It does not claim native FFA ResNet18/56, Tiny ImageNet, or CIFAR-100 parity.

## DeeperForward

Paper: Sun et al., ICLR 2025, [official proceedings paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/7dd309df03d37643b96f5048b44da798-Paper-Conference.pdf). The source `main.py` evaluates the held-out test loader during training, so the adapter does not invoke it. Instead, it constructs the authors' pinned TinyCNN or ResNet, calls the source model's `update()` and validation `pruning()` directly, and persists the model, all per-layer optimizer/scheduler states, CPU/CUDA RNG, sampler state, and train/validation indices at each epoch. Resume loads checkpoint on CPU before model/optimizer/scheduler/RNG restoration. DeeperForward is adapted to a fixed stratified CIFAR-10 train/validation split and does not use the upstream random train/validation split. CPU TinyCNN one-update/evaluation/checkpoint round-trip passed. Real CIFAR/GPU ResNet training remains pending Kaggle verification.

## SGR

Paper: Yang et al., *Towards Interpretable Deep Local Learning with Successive Gradient Reconciliation*, ICML 2024. The implementation follows the published local step: for block `k >= 2`, differentiate local CE with respect to the detached block input using `create_graph=True`; normalize the current and prior local error covectors per sample; minimize local CE plus `lambda * MSE(delta_now, delta_previous)`. The previous covector is retained from the immediately preceding module; the detached feature is the next module's input, so no preceding parameters receive gradients. CIFAR optimizer and coefficient defaults follow the paper's CIFAR recipe (SGD, momentum 0.9, weight decay 5e-4, cosine schedule, lambda 1, batch-size/epoch set by profile). Local classifier is one convolution, global pooling, and linear classifier. A two-step synthetic CPU smoke verified updates, evaluation, atomic checkpoint reload/resume, and test-set isolation. The paper's CNN/ResNet results and GPU runtime are not claimed.

## Theory-aligned comparisons versus native baselines

`ranking_ffa`, `threshold_ffa`, and `aggregate_bp` use the declared package's objective-matched CNN/MLP interfaces. These are separate from native CE BP, native local FFA heads, SGR CE heads, and DeeperForward. Credit-balance diagnostics are emitted only where the declared score/parameter chain supports them. Grouped ranking CNN rows identify strict local-credit decomposition as not applicable. Do not pool these protocols in conclusions.
