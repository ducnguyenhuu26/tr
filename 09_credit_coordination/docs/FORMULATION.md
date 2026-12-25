# Credit Coordination in Deep Local Learning — Frozen Formulation v1

**Paper title (frozen 2026-12-20):** *Where Does Local Credit Go? Coordination versus
Objective Mismatch in Deep Forward-Forward Networks*

Status: **FROZEN v1.2 (2026-12-21; v1.1 2026-12-20; v1 2026-12-19)** for the IJCAI 2027 submission.
**§12 is the v1.2 amendment and takes precedence wherever it differs from §1–§9.** Changing anything in
§1–§6 requires a version bump and a note in §11. Experiments (§7, `GPU_EXPERIMENTS.md`)
may only add runs that this document already names.

Source of truth for the mathematics: this file. Source of truth for the numbers:
`credit_coordination/balance.py`, `diagnostics.py`, `interventions.py` (tests in `tests/`).

---

## 1. Problem statement

**Question.** Fix a local learning rule (Forward-Forward with squared-norm goodness).
At a given network state, the full task gradient tells us how much first-order
descent is *available* at given block-wise update norms. **What fraction of it does
the local rule realize, how does that fraction depend on depth, and which geometric
mechanism controls it?**

**Scope (in).** Instantaneous, same-state, same-batch first-order quantities and
their finite-step consequences; their trajectories during training; fixed-width
residual architectures where a common coordinate system exists (Assumption 1).

**Scope (out).** Generalization; global convergence; cross-entropy BP accuracy gaps
(the reference objective is the aggregate goodness surrogate `T`, §2.3, and the
gap CE-BP ↔ goodness-BP is reported only as context); non-residual CNNs for
mechanistic claims (they get D/Ω/CUE only, §6).

**Thesis (v1).**
1. *Utilization is distinct from signal diversity*: a network can have large
   effective learning capacity (ELC) and well-conditioned local goodness Grams while
   its local rule realizes a vanishing fraction of available descent.
2. *The inverse-depth worst case requires conflicting layers.* In homogeneous
   geometry the order `Θ(1/L)` is attained, but every attaining profile we know
   (circle, tent) contains layers whose local direction opposes the task direction.
3. *In the conflict-free regime that trained networks occupy, two channels can carry
   the deficit*: metric variation (`𝒱 < 0`, Theorem 4 / Corollary 2) and objective
   mismatch (`𝒳`, the per-example reweighting `∇ℓ(m_j)` vs `∇ℓ(m̄)`). Which one
   carries the **depth trend** is an empirical question decided by H3 vs H4
   (`CUE_direct`, §7). The CPU pilot points to mismatch (§8); the paper's thesis
   is written after G2, from the pre-registered rule, not before.

Thesis items 2–3 replace the draft's sentence "even in the absence of adverse
gradient directions" (draft l.54) and "distinguishes cancellation from conflicting
gradients" (draft l.343), which the circle construction contradicts (§5, C7).

---

## 2. Setting

### 2.1 Network
Batch of `n` positive–negative pairs, `N = 2n` examples; `h_j ∈ R^{Nd}` stacks the
batch at layer `j`. Depth-`L` scaled residual network

    h_j = h_{j-1} + L^{-1} f_j(h_{j-1}; w_j),   j ∈ [L],                        (1)

primary block `f_j(h) = GELU(LN(W_j h))` (affine-free LN, no bias), fixed width `d`.
Input stem and label embedding are **fixed** (not trained) and excluded from blocks;
the label enters additively (`h_0 = stem(x) + E y`), embedding rows normalized to 1,
stem rescaled once so that mean initial goodness equals `d` (`initial_goodness_target`).

### 2.2 Goodness, margins, local objectives
`G_{j,i}^± = ‖h_{j,i}^±‖²`, margins `m_{j,i} = G^+_{j,i} − G^-_{j,i}`, negatives drawn
uniformly from the wrong labels.

- Ranking FFA (primary): `ℒ_j = ℓ(m_j)`, `ℓ(m) = (2/n) Σ_i log(1 + e^{−m_i/2})`.
- Threshold FFA (secondary): `ℒ_j = n^{-1} Σ_i [softplus(θ − G^+_{j,i}) + softplus(G^-_{j,i} − θ)]`,
  `θ` = mean initial goodness on a fixed *training* calibration batch.
- **Direct-credit (collaborative) FFA** (v1.1, code key `direct_ffa`):
  `ℒ_j^{DC} = L · ℓ( L^{-1}(m_j + sg[Σ_{k≠j} m_k]) )`, block inputs detached.
  Its gradient is *exactly* the direct credit, `g_j = d_j`, so `e_j = 0`, `𝒳 = 0` and
  `CUE = CUE_direct` by construction (test `test_direct_ffa_gradient_is_exactly_direct_credit`).
  It is forward-only: block `j` needs its own margin and one broadcast scalar per
  example, `ℓ'(m̄)`. **Attribution:** this is the all-layer variant of Collaborative
  Forward-Forward (Lorberbom et al. 2023, arXiv 2305.12393, eqs. 6–8, `γ = Σ_{t≠i}`)
  instantiated with the ranking objective. We do **not** claim it as a new algorithm;
  we use it as the 𝒳-ablating intervention and explain its effect through P1. The
  repo's native `layer_collab` baseline is the prefix variant (`γ_{<i}`), which removes
  only part of the mismatch.

Gradient isolation: block `j` is updated with `g_j = ∇_{w_j} ℒ_j` computed with
`h_{j-1}` detached.

### 2.3 Reference (task) objective
    T(w) = ℓ(m̄),   m̄ = L^{-1} Σ_j m_j.                                        (2)

`T` is the differentiable surrogate of mean-goodness inference. `b_j = ∇_{w_j} T`;
"aggregate BP" trains all blocks on `T`. `T ≠ L^{-1}Σ_j ℒ_j` in general; the
difference is *objective mismatch* (`e_j`, `𝒳`).

### 2.4 Time
Simultaneous flow `ẇ_j = −g_j`; `τ = t/L` absorbs the residual scaling.

---

## 3. Notation (v1 — resolves collisions in the draft)

| Symbol | Meaning | Draft symbol |
|---|---|---|
| `n` | pairs per batch | `B` (collided) |
| `A_j = D_h f_j`, `K_j = D_w f_j` | input / parameter Jacobians | `A_j`, `B_j` (collided with 𝓑) |
| `P_j = (I + A_j/L)···(I + A_1/L)` | forward transport | same |
| `Φ_j = P_j^{-1} K_j`, `M_j = Φ_j Φ_jᵀ ⪰ 0` | effective parameter map, learning metric | same |
| `r_j = ∇_{h_j} ℒ_j`, `r*_j = (D_{h_j} m_j)ᵀ ∇ℓ(m̄)` | local / direct task covector | same |
| `a_j = P_jᵀ r*_j`, `e_j = P_jᵀ (r_j − r*_j)` | pulled-back credit, mismatch | same |
| `S_j = L^{-1} Σ_{k≥j} a_k`, `S_{L+1}=0` | suffix (accumulated) credit = discrete costate | same |
| `p_j = L b_j = Φ_jᵀ S_j`, `d_j = L^{-1} Φ_jᵀ a_j` | scaled task gradient, direct credit | same |
| `𝒟_L = L Σ_j b_jᵀ g_j` | task dissipation of the local flow | same |
| `Ω_L = L Σ_j ‖b_j‖‖g_j‖` | matched-norm oracle budget | `𝒪_L` (collided with big-O) |
| `CUE_L = 𝒟_L / Ω_L ∈ [−1,1]` | credit utilization efficiency | same |
| `c_j = cos(p_j, g_j)` | per-layer alignment | new |

`S_j` is the discrete adjoint/costate of optimal-control views of deep learning
(Li et al. 2018; Sander et al. 2022); the paper must say so.

---

## 4. Measured quantities (exactly what the code reports)

All computed in float64 reductions on a fixed class-stratified validation probe,
eval mode, from three autograd evaluations (task gradient, isolated local gradient,
direct-residual gradient). No transport inverse is formed.

| Report key | Definition | Code |
|---|---|---|
| `D`, `O`, `CUE` | `Σ pᵀg`, `Σ‖p‖‖g‖`, ratio | `balance_from_gradients` |
| `B`, `Q`, `V`, `X` | `½‖p_1‖²`, `½Σ‖d_j‖²`, `½Σ_{j≥2}(‖p_j‖² − ‖p_{j−1}−d_{j−1}‖²)`, `Σ p_jᵀ(g_j − d_j)` | same |
| `*_over_O` | each term divided by `O` (sums to CUE) | runners |
| `CUE_direct` | `(B+Q+V) / Σ‖p_j‖‖d_j‖` — CUE with local residual replaced by the task residual (`e=0` counterfactual) | v1 addition |
| `mismatch_norm_ratio` | `‖g−d‖ / ‖g‖` (stacked) | v1 addition |
| `layer_cos_min`, `frac_layers_negative_cos` | conflict summary of `c_j` | v1 addition |
| `preconditioned_CUE` | CUE of `g ⊘ (√v̂ + ε)` (Adam second moment, no momentum) | v1 addition |
| `ELC`, `ELC_per_layer` | `Σ_j (erank(Γ_j) − 1)`, uncentered sample Gram | `effective_rank` |
| matched steps | `T(w−αg)`, `T(w−αu)` (oracle), random/scalar controls, curvatures | `evaluate_matched_steps` |

**Reporting rule (adopted from Hao et al. 2026).** CUE is an aggregate weighted
cosine; it must always be reported together with the per-layer distribution
(`layer_cos_min`, median, `frac_layers_negative_cos`) and a reference-validity
check `min_j ‖p_j‖ / max_j ‖p_j‖` (flag if `< 1e-6` or `‖p_j‖` at float floor).

---

## 5. Results and their status

| ID | Statement | Status | Evidence |
|---|---|---|---|
| **P1** (draft Thm 1) | `𝒟 = 𝓑 + 𝒬 + 𝒱 + 𝒳` with `𝓑 = ½‖S_1‖²_{M_1}`, `𝒬 = (2L²)^{-1}Σ‖a_j‖²_{M_j}`, `𝒱 = ½Σ_{j≥2} S_jᵀ(M_j − M_{j−1})S_j`, `𝒳 = L^{-1}Σ S_jᵀM_j e_j`; parameter-space form (10). | Proved (polarization + telescoping). **Rename to Proposition / "balance identity"**; the content is the interpretation in transported coordinates. | V1, V2, dense transport: errors ≤ 1e-15. |
| **T2** (draft Thm 2) | Continuous-depth limit of P1; `𝒬 = O(1/L)`. | Proved under Assumption 2. Must discuss that i.i.d.-initialized ResNets need not satisfy A2 (Sander et al. 2022; Feng & Lu 2026). | V3 quadrature. Empirically `Q/O` falls ≈ `1/L` (C3). |
| **T3** (draft Thm 3) | Circle family: `ELC = 3L/5`, `H_j = 4L^{-2} I`, `CUE = L sin²(π/2L) → π²/(4L)`. | Proved. **Correction:** layer cosines reach `−cos(2π/L) → −1` (measured −0.71, −0.92, −0.98 at L = 8, 16, 32); the family is *not* conflict-free. | V1; `test_circle_construction_contains_conflicting_layers`; C7. |
| **T3-stab** | CUE·L of perturbed circles stays in `[2.2, 3.0]` for relative weight perturbation ≤ 0.2, `L ∈ {4,…,64}`. | Numerical (open-set evidence), to be stated as a remark. | C2. |
| **C1** (draft Cor 1) | Homogeneous geometry, `e = 0`: `CUE ≥ (1/2L)·√(2L/(L+1)) ≥ 1/(2L)`. | Proved (draft proof with the sharper `Σ_j‖S_j‖² ≤ E(L+1)/(2L)`). **Code V3 asserted `≥ 1/(L+1)`**, stronger and unproved — now labeled as a checked conjecture only. | C1: no violation of either. |
| **P-tent** (new) | Tent profile (even `L = 2m`): `a_j = −m/(m+1)·v` for `j ≤ m`, `a_j = v` after. `CUE = 2(L+1)/(L²+2L+2) ~ 2/L`. | Proved by direct calculation (minimize `N(α) = c − αm + α²c`, `c = (m+1)/2`, at `α = m/(m+1)`). Smaller than the circle. Half the layers have `c_j = −1`. | C1 adversarial search matches it to 5 digits for L = 4, 8; C7. |
| **Conj-A** | Homogeneous class infimum equals the tent value (`L·CUE → 2`). | Conjecture. | C1: adversarial `L·min CUE` = 1.20, 1.54, 1.76, 1.88, 1.94, 1.97 for L = 2…64. |
| **Conj-B** | Conflict-free homogeneous profiles (`c_j ≥ 0` ∀j) satisfy `CUE ≥ c·L^{−1/2}`; the `1/L` order needs conflicting layers. | Conjecture (most valuable open theory item; a proof would sharpen Thesis 2). | C7 (full run): constrained minimum gives `√L·CUE` = 0.97, 0.91, 0.88, 0.94, 1.15 at L = 4, 8, 16, 32, 64 (while `L·CUE` = 1.9 → 9.2), i.e. `≈ L^{-1/2}`; local optimizer, so these are upper bounds on the infimum. |
| **T4** (draft Thm 4) | Universal descent over smooth profiles iff `M′ ⪰ 0` (`e = 0`). | Proved. | — |
| **Cor2** | Constant-rank rotating range: no positive scalar schedule restores universal descent. | Proved. Add: `rank M_j ≤ p_j < Nd` whenever `n > d/2`, so rank-deficient, rotating metrics are the *generic* minibatch regime. Add a remark that a non-scalar preconditioner (Adam) is outside the corollary (tested in G4). | — |
| **F15** (draft eq. 15) | Finite-step gap bound and quadratic ratio `CUE² κ_u/κ_g`. | Proved. | C4: small-step ratio = CUE (median error 2e-4); at training LR the quadratic ratio predicts 0.948 vs measured 0.945. |

---

## 6. Assumption scope per architecture (what may be interpreted)

| Architecture | Assumption 1 | Report | Interpret B/Q/V/X? |
|---|---|---|---|
| `TheoryResidualMLP` (primary) | yes (`‖A_j‖ < L`, fixed width) | all | **yes** |
| `residual_cnn` (fixed channels, `x + GELU(LN(conv x))/L`) | yes | all | **yes** |
| ResNet18/56 (stride, channel change, BN) | no across stages | D, Ω, CUE, per-layer cos | no — "parameter-space accounting" only |
| CNN3/6/9/12 (plain) | no | D, Ω, CUE, per-layer cos | no |
| grouped horizons | identity not defined for grouped `g` | D, Ω, CUE | no |

Earlier experiment profiles E4 (spectral, CNN3), E5 (grouped CNN12), E7 (CNN3 oracle)
overlap Wu et al. (2026) Tables 1/3 and fall outside Assumption 1; they are **not**
part of the v1 paper and may appear only in an appendix as replication.

---

## 7. Hypotheses, operationalization and decision rules (pre-registered)

Primary testbed: CIFAR-10, `TheoryResidualMLP`, width 128, batch 128, SGD with LR
selected per method@depth by the G1 grid (best final-epoch validation accuracy; grid
must not select an edge). Five seeds for confirmatory items; seed is the unit of
analysis; 95% intervals are t-intervals over seeds (bootstrap only with ≥ 10 seeds).
The official test split is opened once, after §7 analyses are frozen.

| H | Claim | Measured as | Supports if | Refutes / revises if |
|---|---|---|---|---|
| **H1** depth | Utilization falls with depth during training (not at init). | Slope `γ` of `log CUE_ep` on `log L` (ranking FFA, epochs 10 and 50), and the same at epoch 0. | `γ_ep50 < 0` with 95% CI excluding 0 **and** `γ_ep0 ≥ γ_ep50`. | CI of `γ_ep50` includes 0 → drop depth-scaling claim, keep T3 as worst-case only. |
| **H2** first order | CUE governs matched-norm descent. | (a) small-step ratio `ΔT_local/ΔT_oracle` vs CUE at multiplier 1e-2; (b) Spearman ρ between CUE and the ratio at the training LR across depth×epoch×seed. | (a) median abs error < 1e-2; (b) ρ ≥ 0.6. | (a) fails → implementation bug, stop; 0.3 ≤ ρ < 0.6 → report as 'moderately predictive', state validity radius from F15; ρ < 0.3 → restrict claims to infinitesimal steps. |
| **H3** geometry | The *depth trend* of the deficit is carried by coordination (`𝒱 < 0`), not only by mismatch; scalar per-block LR schedules do not remove it. | Slope of `log CUE_direct` on `log L` (`γ_direct`); `V/O`; G4: CUE across {uniform, increasing, decreasing} × {SGD, Adam}; `preconditioned_CUE`. | `γ_direct < 0` with CI excluding 0, `V/O < 0` at every depth, schedule effects smaller than the 16 → 64 depth effect. | `γ_direct` CI includes 0 while `γ < 0` → **the depth decay is objective mismatch**; Thesis 3 becomes "trained FFA is coordination-efficient; depth costs come from local reweighting", theory T3/T4 stay as worst-case/mechanism results. |
| **H4** mismatch | Objective mismatch and coordination are separable; threshold FFA loses mostly to mismatch. | `CUE` vs `CUE_direct`, `mismatch_norm_ratio` (ranking vs threshold). | `CUE_direct(threshold) ≈ CUE_direct(ranking)` while `CUE(threshold) ≪ CUE(ranking)`. | — (descriptive). |
| **H5** diversity ≠ utilization | ELC and CUE dissociate across depth. | Total ELC vs CUE across `L` at fixed epoch. | ELC increases while CUE decreases with `L`. | Both move together → weaken Thesis 1 to the constructive T3 only. |
| **H6** (exploratory) | Early CUE / `V/O` predicts the final gap to aggregate BP. | Rank correlation across depth×seed. | Reported, not claimed. | — |

**Freeze gate.** The architecture/protocol is frozen when (i) tests and V1–V3 pass,
(ii) the CPU pilot reproduces H2(a), and (iii) the G1 grid selects no edge LR.
(i)–(ii) are satisfied on CPU (§8); (iii) is the first GPU step.

---

## 8. CPU pilot (sklearn digits, 8×8, 10 classes) — methodology check only

Script: `scripts/cpu_methodology_check.py`; output: `results/cpu_methodology_check/`.
Not paper evidence (tiny dataset, short training); it verifies that every measurement
in §4 behaves as the theory predicts and that the hypotheses are testable.

Quick-run findings (width 64, 10 epochs, 2 seeds; full-run numbers in
`results/cpu_methodology_check/` supersede these):

- **Init vs training (H1) — full run (L = 2…32, 3 seeds, 30 epochs).** Slope of
  `log CUE` on `log L` (ranking FFA): `γ = +0.009` at init, `+0.026` at epoch 1,
  `−0.21 ± 0.10` at epoch 15, `−0.24 ± 0.06` at epoch 30. CUE = 0.94 / 0.81 / 0.62 /
  0.53 / 0.52 at L = 2 / 4 / 8 / 16 / 32: the decay **plateaus** after L = 16, so G2
  must report a plateau fit next to the power law. Far from `1/L`.
- **γ vs γ_direct.** `γ_direct = −0.033 ± 0.02` at epoch 30 (aggregate-BP states:
  `γ = −0.18`, `γ_direct = −0.017`). About 85 % of the depth trend is mismatch.
- **Mechanism (H3 vs H4) — full run, 30 epochs, 3 seeds, LR grid.** Ranking FFA,
  L = 4 → 16, at each LR: `CUE` 0.87–0.93 → 0.58–0.69, but `CUE_direct` only
  0.96–0.99 → 0.92–0.93, while `mismatch_norm_ratio` grows 0.33–0.49 → 0.76–0.87.
  `V/O` is strongly negative everywhere (−0.6 … −1.4) and is offset by a large `B/O`.
  **On digits the depth decay of CUE is mostly objective mismatch, not coordination**
  — the opposite of the draft's emphasis. This is why H3 is now decided by
  `γ_direct` and why G2 must be run before the thesis sentence is written.
- **Threshold FFA (H4)** — the cleanest result: `CUE ≈ 0.004–0.011` at every LR and
  depth, `CUE_direct ≈ 0.85–0.93`, `mismatch_norm_ratio = 1.000`, median layer cosine
  ≈ 0, 30–75 % of layers negative. The threshold local direction is essentially
  orthogonal to the task direction; its coordination, if it followed direct credit,
  would be as good as ranking's.
- **LR dependence.** CUE moves with LR as much as with depth (aggregate-BP state at
  L = 16: 0.83 at lr 0.1 → 0.44 at lr 10). Cross-depth CUE comparisons are therefore
  valid only at per-depth selected LR (G1).
- **Conflict-free regime.** `frac_layers_negative_cos = 0` and min layer cosine
  ≈ 0.41 in every trained ranking network — the regime of Conj-B, not of T3/tent.
- **H2 — full run (60 states per method).** Ranking: at step multiplier 1e-2 the
  ratio equals CUE (median error 6e-4, Spearman 0.90) — H2(a) passes. At the training
  LR, Spearman(CUE, ratio) = **0.53**, below the pre-registered 0.6 (quick run: 0.66);
  quadratic prediction error 0.10; at 10× it fails (ρ = −0.38). Threshold: exact only at
  1e-4 (error 6e-3); curvature `κ` is 10⁷–10⁸, so first order is useless beyond
  infinitesimal steps. **Pre-registered consequence:** H2(b) is the claim most at
  risk; the paper must present CUE as an instantaneous efficiency with a measured
  validity radius, not as a predictor of training-step progress, unless G3 gives ρ ≥ 0.6.
- **H4.** Threshold-FFA CUE ≈ 0.05–0.12 at every depth; to be decomposed with
  `CUE_direct` (added in v1).
- **H5.** At epoch 10, ELC/layer grows with L (1.4 → 3.1) while CUE falls (0.91 → 0.57).
- **Fairness.** Even on the widened grid the best LR at L = 16 is the top value
  (10) for ranking FFA and aggregate BP (block gradients scale as `1/L`); the GPU
  grid reaches 30 and edge selection blocks the campaign (`scripts/select_lr.py`). Aggregate-BP and FFA reached similar accuracy on digits,
  so accuracy is a context variable, not the outcome.
- **Schedules and Adam (H3, L = 16, 30 epochs, 3 seeds).** CUE: SGD increasing
  0.47 ± 0.06, uniform 0.53 ± 0.05, decreasing 0.56 ± 0.05; Adam 0.55 ± 0.12 raw,
  0.66 preconditioned. The schedule range (≈ 0.09) is a third of the depth effect
  L = 4 → 16 (≈ 0.28), and accuracy is unchanged (0.94). Schedules move `V/O`
  (−0.22 … −0.46) far more than CUE — consistent with Cor. 2.

- **C8 — direct-credit (collaborative) arm, full run** (`results/c8_direct_credit/`;
  L = 2…32, 5 seeds, 30 epochs, LR selected per method@depth on {0.3, 1, 3, 10, 30}).
  CUE at epoch 30, ranking / direct / (local rule at aggregate-BP states):

  | L | ranking | direct | agg-BP state |
  |---|---|---|---|
  | 2 | 0.929 | 0.944 | 0.819 |
  | 4 | 0.791 | 0.895 | 0.555 |
  | 8 | 0.620 | 0.865 | 0.442 |
  | 16 | 0.527 | 0.851 | 0.431 |
  | 32 | 0.511 | 0.830 | 0.384 |

  - Slopes (mean ± sd over 5 seeds): ranking `γ = −0.233 ± 0.047`; direct
    `γ = γ_direct = −0.045 ± 0.020` (CI excludes 0); all arms `γ ≈ +0.008` at init.
  - Direct removes **75–81 %** of ranking's depth loss at every L ≥ 4. 𝒳 ≈ 1e-8
    (exactly zero up to float error), `mismatch_norm_ratio` < 1e-6.
  - The residual is coordination: for direct, `V/O` = −0.21 / −0.40 / −0.55 / −0.70 /
    −0.93, negative at every depth and growing with L. Both channels are present:
    mismatch carries most of the trend, coordination the rest (H3 passes, weakly).
  - `frac_layers_negative_cos = 0` for every arm and depth (conflict-free regime).
    Min layer cosine: direct 0.68–0.92; ranking 0.18–0.92.
  - Accuracy is identical across arms (0.955–0.963), so digits cannot discriminate
    accuracy. ELC/layer for direct stays flat (0.95–1.10 for L ≥ 4) while ranking
    grows to 1.33.
  - H2 on C8 states (n = 150 per multiplier): at 1e-2, ρ = 0.83 and median error
    0.002 (H2(a) passes). At the training LR, ρ = 0.11; at 10×, −0.22. **By the
    pre-registered rule (ρ < 0.3), H2 claims are restricted to small steps.** The
    paper presents CUE as an instantaneous efficiency with a measured validity
    radius. G3 can still overturn this on CIFAR-10.
  - **LR scaling.** For every arm the selected LR grows roughly ∝ L (direct: 1, 1,
    3, 10, 30 for L = 2…32), and L = 32 selects the top edge (30). Block gradients
    scale as 1/L under the residual 1/L scaling. → v1.1 extends the G1 grid to 100
    so that L = 64 is not edge-selected. Above the optimum, accuracy is flat: on
    the direct arm, lr ≥ 3 is within 0.5 pt of best at every L ≥ 8. Tuning is cheap.

**Methods lock v1.1 (2026-12-20; thesis sentence superseded by §12.1).** The arm set is final:
1. ranking FFA (primary local rule);
2. direct-credit / all-layer collaborative FFA (𝒳 = 0 intervention, after Lorberbom et al.);
3. threshold FFA (H4);
4. aggregate goodness-BP (reference).

No further algorithmic changes. The only v1.1 changes are the G1 grid extension (adds
lr = 100) and the H2 scope statement above. The thesis sentence, pending G2, is:
*"Trained FF loses credit with depth mainly through objective mismatch, which
collaboration removes; the remainder is coordination (𝒱 < 0), which no scalar
schedule repairs."* If G2 contradicts it, the H3/H4 decision rule applies unchanged.

**Freeze status (2026-12-19).** Gates (i) and (ii) of §7 pass on CPU (69 tests pass,
2 CUDA-only skipped; V1–V3 pass with the proved bound). Gate (iii) is the first GPU
step. The architecture, metrics, hypotheses and decision rules above are frozen; the
*thesis sentence* for Thesis 3 is deliberately conditional on the H3/H4 rule.

---

## 9. Threats to validity (to state in the paper)

1. The reference is goodness-BP (`T`), not CE-BP; context table reports both.
2. Fixed random stem/label embedding: accuracy is low in absolute terms; mechanistic
   quantities do not depend on stem training (ablation: none in v1).
3. CUE is first order; F15 and G3 bound how far it extrapolates.
4. Diagnostics use a fixed validation probe in eval mode (no BN in the v1 testbeds).
5. Aggregate cosines can mislead (Hao et al. 2026): per-layer reporting is mandatory.
6. Label overlay in CNNs injects the label into a few pixels; only `residual_cnn`
   is used mechanistically, and only as external validity.

## 10. Related work the paper must position against (gap found in review)

Lorberbom et al. 2023 (Collaborative FF — our 𝒳 = 0 arm); Beigzad 2025
(arXiv 2512.17531, collaborative FF variants); Wu, Delrocq, Gerstner, Bellec 2026
(arXiv 2601.21683, local–global gradient equivalence in local SSL);
Wu et al. 2026 (*Price of Locality*, v2 16 Dec 2026); Hao, Wan, Zhai 2026
(arXiv 2606.21126, cosine reporting failures); Yousefiramandi 2026 (2605.06240,
cumulative-goodness free-riding); Giannitrapani 2026 (2607.12501, goodness gauge);
Mono-Forward (2501.09238, objective–locality decomposition); Rubbi et al. 2026
(2612.09117); Sun et al. ICLR 2025 (DeeperForward); Li et al. 2018 (MSA/PMP costate);
Sander et al. 2022 and Feng & Lu 2026 (depth limits); Wang et al. ICLR 2021 (InfoPro);
Refinetti et al. 2021 (alignment dynamics).

## 11. Change log
- v1 (2026-12-19): notation fixes (§3); added CUE_direct, mismatch ratio, conflict
  summary, preconditioned CUE; tent profile and Conj-A/B; corrected T3 narrative;
  scoped architectures (§6); pre-registered H1–H6; demoted E4/E5/E7.
- v1.1 (2026-12-20): collaborative arm `direct_ffa`; G1 grid extended to lr = 100; H2 scope.
- v1.2 (2026-12-21, before any G2 run): §12.
- v1.2, execution notes (2026-12-21, before any GPU result): G1 may run from a later commit than
  `77ea17c` if it has not started (same config and data order). The training step evaluates all
  detached blocks in one batched product; gradients equal the per-block ones to 1e-10 in float64
  (`tests/test_fast_training.py`), so float32 runs differ from `77ea17c` by rounding only. TF32 is off. An
  edge LR extends that cell once by 3× and 10×. Exploratory LR-robustness reading of G1 (S8 in
  `SCENARIOS.md`). No arm, hypothesis, threshold or run was changed.

## 12. Amendment v1.2 (2026-12-21)

Written before any G2–G6 result exists. G1 (validation accuracy only) is unaffected and stays
pinned at commit `77ea17c`. The arms, architecture and training protocol of v1.1 are unchanged.
Section 6 of the paper follows `EXPERIMENT_DESIGN.md`.

### 12.1 Corrected thesis sentence
The v1.1 sentence ("loses credit mainly through mismatch") is withdrawn. On C8 (digits, ranking
checkpoints, epoch 30) `𝒳 > 0`: the local pair weights *raise* `𝒟`, but raise `Ω` more. Ratios
ranking / collaborative at L = 2, 4, 8, 16, 32: `𝒟` 1.12, 1.26, 1.45, 1.34, 1.38; `Ω` 1.17, 1.53,
2.16, 2.32, 2.47. The candidate sentence, conditional on G2, is:
*"Local pair weights spend a larger update budget without a proportional gain in descent; the
deficit that remains under collaboration is coordination."*
Never write that mismatch "removes" or "loses" descent unless `𝒳 < 0` is measured.

### 12.2 Theory status (replaces the matching rows of §5)
| Statement | Status |
|---|---|
| Conflict-free homogeneous profiles satisfy `CUE ≥ 1/(2√L)`, with matching order (old Conj-B) | **Proved** (paper Thm. 2) |
| Worst case `CUE ≥ (1/2L)√(2L/(L+1))` (C1) | Proved (paper Thm. 1) |
| Positive block rates restoring a common metric exist iff `range(M_j) ⊆ range(M_{j+1})` for all j | Proved (paper Thm. 3) |
| Conj-A (exact homogeneous infimum) | Open; not claimed in the paper |

Thms. 1–2 assume a **common metric**. They are benchmarks for trained networks, not bounds on them.

### 12.3 Assumption 1
The proofs use only that every `F_j = I + A_j/L` is invertible; `‖A_j‖₂ < L` is sufficient, not
necessary. One-seed pilot: the norm condition holds at initialization (max ≈ 3.2) but fails after
training in 38–100 % of blocks at L = 4, 8 and 0–12 % at L = 16. The working assumption is therefore
**"F_j is invertible for every j"**. The four-term computation needs no inverse and stays exact; only
reading `𝒱` as metric variation needs it.

### 12.4 New measurements
| File / key | Definition | Where |
|---|---|---|
| `rules.csv` | `D, O, CUE, B, Q, V, X`, conflict summary for **all three** local rules at every diagnostic checkpoint of every arm, on probe 0. `B, Q, V` are shared, so row differences are paired. Threshold uses the goodness threshold calibrated at initialization. | G2, G4, G6 |
| `transport.csv` | per block: `sigma_min`, `sigma_max` of `F_j`, `jacobian_norm_max = max_i ‖A_{j,i}‖₂`, `norm_condition_holds` | epochs 0, 10, 50; 8 probe pairs (16 states) |
| `negative_budget_share` | `Σ_{b_jᵀg_j<0} ‖b_j‖‖g_j‖ / Σ_j ‖b_j‖‖g_j‖` | every diagnostic row |

`transport.csv` samples 16 states, so its `sigma_min` is an *upper* bound on the minibatch value: it
can reveal a failure of invertibility but cannot certify its absence. Report it as measured.
Both files are MLP-only; the residual CNN reports `CUE`, `CUE_direct`, the four terms and
`negative_budget_share`.

### 12.5 Decision rules (added or changed)
| H | Rule |
|---|---|
| **H3** (G4 part) | Collaborative FF only (`𝒳 = 0` isolates coordination), L ∈ {16, 64}: SGD {uniform, increasing, decreasing} and Adam uniform. Supported if the range of CUE over SGD schedules is smaller than the L = 16 → 64 change of CUE. The table describes three schedules on realized profiles; it neither proves nor refutes Thm. 3, which concerns all profiles. |
| **H4** | At ranking checkpoints, per seed, `δ = log(Ω_rank/Ω_direct) − log(𝒟_rank/𝒟_direct)`, epoch 50. Supported at a given L if the 95 % t-interval of `δ` lies above 0. The sign of `𝒳` decides the wording (§12.1). |
| **Conflict** | If the mean `negative_budget_share` at epoch 50 is ≥ 0.05, opposing blocks are material and the reference curve is Thm. 1; below 0.05 it is Thm. 2. |
| **Transport** | If any `sigma_min < 1e-3`, `𝒱` at that checkpoint is reported as an accounting term, not as metric variation. |
| **H7** external validity | For each of Fashion-MNIST MLP, CIFAR-100 MLP, CIFAR-10 residual CNN (3 seeds): the sign of the H4 effect at the largest L, and the sign of `γ` for ranking FF. Replicated only if both signs match G2. Failures are reported in the same table. |
| **No depth effect** | If the CI of `γ_ep50` includes 0, the depth claim is dropped (H1 rule, unchanged). |

### 12.6 Runs
- G4: 30 new jobs (`g4_geometry.json` 20, `g4_adam.json` 10); the uniform SGD row is taken from G2
  and must therefore come from the same commit and LR table. G1b: collaborative arm only.
- G5: {ranking, collaborative}, one LR grid **per depth** (the best LR grows with L); LRs are no
  longer copied from 8 blocks to 4 and 16.
- G6 (new): Fashion-MNIST and CIFAR-100, residual MLP, {ranking, collaborative} × L ∈ {4, 16, 64}
  × 3 seeds × 50 epochs, each with its own LR grid. Fashion-MNIST is zero-padded to 32×32 and repeated
  over three channels, so the network is unchanged. CIFAR-100 uses 2 probe pairs per class (200 pairs).

## 13. Follow-up study (2026-12-23, exploratory)

Written after the results of §7 and §12 were seen and before any run below. In the paper these
results are labelled as a follow-up. The rules of §7 and §12.5 and their outcomes do not change.

A CPU pilot was also seen before the rules below were written (sklearn digits, width 64, 10 epochs, two
seeds, L ∈ {4, 32}, LR ∈ {0.03, 0.3, 3}). Collaborative CUE at L = 32 and LR 3 was 0.91 for `a = 1`,
0.74–0.81 for `a = 1/2` and 0.61–0.62 for `a = 0`; at L = 4 it was 0.86–0.94 for all three. No block
opposed the task, and accuracy did not follow CUE. The direction of S1 is thus expected, not blind.

**Question.** In every main run each branch is divided by `L`. Collaborative CUE then hardly moves with
depth. Is that a property of coordination, or of the scaling?

- **S1, residual scaling.** Branches are divided by `L^a`, `a ∈ {1, 1/2, 0}` (`residual_exponent`).
  {ranking, collaborative, BP} × L ∈ {4, 16, 64} × 5 seeds × 50 epochs, one LR grid per `a`.
  Goodness is calibrated on the state entering block 1 (`goodness_calibration_scope: input`), because
  the branches alone can exceed a target over all blocks when `a < 1`. The arm `a = 1` is therefore run
  again and is the control. `a = 0` leaves the regime of the depth limit in §2.
- **S2, more seeds.** Fashion-MNIST and CIFAR-100, seeds 3–6 with the LRs already selected in G6.
  Pooled with seeds 0–2 this gives seven seeds. Both the three-seed and the pooled result are reported.
- **S3, width.** Width 512, three seeds, one LR grid.
- **Test accuracy.** `scripts/evaluate_test.py`, once, for the G2 and G6 checkpoints.

**Reading rules** (t intervals over seeds, epoch 50):

| Outcome | Condition |
|---|---|
| Coordination limits depth without inverse-depth scaling | Slope of `log CUE` on `log L` for the collaborative arm at `a = 1/2` is below 0, and below the slope at `a = 1` on the same seeds; both intervals exclude 0. |
| Coordination stays mild | The same slope at `a = 1/2` has an interval inside (−0.05, 0.05). |
| Inconclusive | Anything else. |
| Coordination costs accuracy | At L = 64, BP minus collaborative accuracy has an interval above 0. |

`a = 0` is read by the same rules and reported whatever it shows. If CUE ≤ 0 in some seed the slope is
undefined and CUE itself is reported. If an LR stays at a grid edge after one extension, that family
stops and the others continue. Diverged runs are counted and reported.

## 14. Confirmation runs (2026-12-24)

Written after the results of §13 were seen and before any run below. The scaling result of S1 is so far
measured on CIFAR-10 only. On CIFAR-100 the collaborative slope is already negative at `a = 1`
(−0.035 ± 0.006), so the picture may differ there.

- **R1, scaling on other data.** S1 with `a ∈ {1, 1/2}` on Fashion-MNIST and CIFAR-100: the same three
  rules, L ∈ {4, 16, 64}, 5 seeds, 50 epochs, one LR grid per data set and `a`. `a = 1` is run again
  because S1 calibrates the input state, unlike G6.
- **R2, seeds.** Width 512, seeds 3–6 at the LRs selected in S3. Pooled with seeds 0–2 this gives seven.
- **Turning.** `scripts/measure_turning.py` on the collaborative checkpoints of S1 and R1. No training.
- **Test accuracy.** `scripts/evaluate_test.py`, once, after all runs above are finished, for every stage
  whose accuracy the paper reports. This replaces the list in §13. No run is added or selected afterwards.

**Reading rules** (95% t intervals over seeds, epoch 50, probe 0):

| Question | Confirmed if |
|---|---|
| R1, per data set | The collaborative slope at `a = 1/2` is below 0 and below the slope at `a = 1` on the same seeds; both intervals exclude 0. |
| R1, overall | Confirmed on both data sets. If on one only, the paper names it. If on neither, the claim is limited to CIFAR-10. |
| R2 | The ranking slope is below 0 and, on ranking checkpoints, local weights raise the budget more than the descent at L = 64 (interval of the log ratio above 0), over seven seeds. |
| Turning | Predictions D4 and D5 of `THEORY_TURNING.md`, on S1. On R1 the same two are reported. |
| Test accuracy | The paper reports test accuracy in place of validation accuracy, whatever it shows. The comparison read first is collaborative minus ranking at L = 64 on G2, S1, S2 with G6, and S3 with R2. |

Already seen for turning: a pilot on digits, and Fashion-MNIST at `a = 1` (G6, collaborative, 3 seeds).
There ϑ was 0.60, 0.68 and 0.70 rad at L = 4, 16 and 64.

**Outcomes** (2026-12-24, written before the test split was opened). All 580 runs finished.

| Question | Outcome |
|---|---|
| R1, Fashion-MNIST | Confirmed. Slope −0.103 ± 0.013 at `a = 1/2`; paired difference −0.083 ± 0.022. |
| R1, CIFAR-100 | Confirmed. Slope −0.065 ± 0.017; paired difference −0.030 ± 0.019. |
| R1, overall | Confirmed on both data sets. |
| R2 | Confirmed. Ranking slope −0.040 ± 0.011; log ratio at L = 64 0.104 ± 0.025. |
| Turning, D4 | Holds on S1. On R1 the growth at `a = 1/2` is not resolved on Fashion-MNIST. |
| Turning, D5 | Fails on S1 at `a = 0`, L = 64, and on CIFAR-100 at `a = 1`. |

One block of collaborative FF opposes the task (Fashion-MNIST, `a = 1/2`, L = 64, epoch 5, cosine −0.05), so
"no opposing block" no longer holds without exception. Tables: `docs/experiment_design/make_confirm_tables.py`.

**Test split** (2026-12-24, opened once with `evaluate_test.py`, 604 networks, no run added or removed afterwards).
Comparison read first, collaborative minus ranking at L = 64, in points:

| Network | Test | Validation |
|---|---|---|
| G2, CIFAR-10 | 1.79 ± 0.52 | 1.56 ± 0.54 |
| S1, CIFAR-10, `a = 1` / `1/2` / `0` | 1.92 ± 0.52 / 0.61 ± 0.71 / 0.08 ± 1.11 | 1.68 ± 0.53 / 0.34 ± 0.89 / 0.90 ± 1.51 |
| G6 with S2, Fashion-MNIST | 1.03 ± 0.12 | 1.01 ± 0.24 |
| G6 with S2, CIFAR-100 | 0.81 ± 0.18 | 0.88 ± 0.30 |
| S3 with R2, width 512 | 0.82 ± 0.42 | 1.24 ± 0.50 |

On G2 aggregate BP is ahead of collaborative FF by 0.4 to 0.7 points on test, with intervals that exclude 0 at
L = 8, 16 and 32. On validation no depth resolved this difference. The paper reports the test values.
Tables: `docs/experiment_design/make_test_tables.py`.

## 15. Larger depth (2026-12-24)

Written after the results of §7, §13 and §14 were seen, including the test split, and before any run below.
This study measures utilization only. The test split is not opened again, and no accuracy of these runs is
used as evidence for the paper.

**Why.** One power law over L ∈ {4, 16, 64} hides a change of slope. For collaborative FF the local slope of
`log CUE` on `log L` is (95% t, five seeds):

| Data | `a` | 4 → 16 | 16 → 64 |
|---|---|---|---|
| CIFAR-10 | 1 | −0.014 ± 0.008 | 0.000 ± 0.005 |
| Fashion-MNIST | 1 | −0.033 ± 0.019 | −0.008 ± 0.016 |
| CIFAR-100 | 1 | −0.054 ± 0.023 | −0.017 ± 0.008 |
| CIFAR-10 | 1/2 | −0.068 ± 0.007 | −0.049 ± 0.021 |
| Fashion-MNIST | 1/2 | −0.134 ± 0.039 | −0.072 ± 0.046 |
| CIFAR-100 | 1/2 | −0.112 ± 0.010 | −0.019 ± 0.032 |

On CIFAR-100 the difference between the two scalings is absent after L = 16 (0.002 ± 0.026). Depth 4 is also
where Assumption 1 fails most often. The question is what happens beyond L = 64.

**Prediction (proposition).** Let t_j = (j−1)/L and let the pairs (a_j, Φ_j) be independent across blocks, with
a law that depends only on t_j, E a_j = α(t_j), E[Φ_j Φ_jᵀ a_j] = ν(t_j), and E‖a_j‖² and E[‖Φ_j‖⁴ ‖a_j‖²] bounded
uniformly in j and L. For
S(t) = ∫_t^1 α, suppose α, ν and ω(t, s) = E[‖Φ_jᵀ s‖ ‖Φ_jᵀ a_j‖] at t_j = t are continuous. Then, in probability,

  D_L → D_∞ = ∫ S(t)ᵀ ν(t) dt,  Ω_L → Ω_∞ = ∫ ω(t, S(t)) dt,

so CUE_L → D_∞ / Ω_∞ whenever Ω_∞ > 0. Deterministic smooth profiles are the special case without noise.

*Proof.* S_j = L⁻¹ Σ_{k≥j} a_k has mean L⁻¹ Σ_{k≥j} α(t_k), which converges to S(t_j) uniformly in j by
continuity. Its deviation from the mean is a sum of independent centred terms of variance O(L⁻²), so by Doob's
inequality max_j ‖S_j − S(t_j)‖ → 0 in L². Now D_L = L⁻¹ Σ_j S_jᵀ M_j a_j and
Ω_L = L⁻¹ Σ_j ‖Φ_jᵀ S_j‖ ‖Φ_jᵀ a_j‖. Replacing S_j by S(t_j) changes either sum by at most
max_j ‖S_j − S(t_j)‖ · L⁻¹ Σ_j ‖Φ_j‖² ‖a_j‖, whose second factor is bounded in expectation. What remains are averages of
independent terms with bounded second moments, whose means are Riemann sums of the two integrals. ∎

With D_∞ > 0 the slope of `log CUE` tends to zero, so no power law with nonzero slope can hold for all L.
The independence is an idealization: training couples the blocks, and with `a = 1` it is a hypothesis that trained
networks approach such profiles. For `a < 1` the transport P_j need not stay bounded, so nothing is predicted.

**Runs (R3).** S1 and R1 with `a ∈ {1, 1/2}` on three data sets, ranking and collaborative FF, L ∈ {64, 128, 256},
seeds 0–9, 50 epochs. The rate is the one already selected at L = 64 and is the same at every depth, so there
is no new selection and depth is not confounded with the rate. L = 64 is run again to have all depths from one commit;
seeds 0–4 at L = 64 repeat earlier networks. One ranking rate (CIFAR-100, `a = 1/2`) is 100, at the upper end of
its first grid. Diverged runs are counted and reported.

**Reading rules.** Epoch 50, probe 0. s is the least-squares slope of `log CUE` on `log L` over L = 64, 128, 256
in one seed, for collaborative FF, with a 95% t interval over seeds.

| Reading | Condition, per data set and `a` |
|---|---|
| Levels off | Interval of s inside (−0.03, 0.03). Quadrupling depth then changes CUE by about 4% at most. |
| Keeps declining | Interval of s below 0 and not inside (−0.03, 0.03). |
| Unresolved | Anything else. |

- **P1.** `a = 1` levels off on each data set. This is the prediction above. If a data set keeps declining, the paper says that
  the depth limit does not describe it at these depths.
- **P2.** The slope at `a = 1/2` is below the slope at `a = 1` on the same seeds, with an interval that excludes 0.
  Where this holds and `a = 1/2` keeps declining, the paper keeps "coordination declines with depth". Where it does
  not, the paper says that weaker scaling lowers utilization but does not make it decline further with depth.
- **P3.** The same slope for shared weights on the ranking checkpoints is reported beside P1 and P2 without a rule.
- If CUE ≤ 0 in some seed the slope is undefined; that family is then unresolved and CUE is reported.

**Probe size.** `scripts/measure_probe_size.py` measures the same checkpoints on 100 and on 1000 validation pairs.
Reported whatever it shows. The conclusion on a family is called sensitive to the probe if its reading above
changes between the two sizes.

Tables: `docs/experiment_design/make_deep_tables.py`, written before the runs.

**Outcome (2026-12-26, all 360 runs finished).** Slopes of collaborative FF over L = 64, 128, 256, ten seeds.

| Data | `a` = 1 | reading | `a` = 1/2 | reading | P2 |
|---|---|---|---|---|---|
| CIFAR-10 | +0.002 ± 0.001 | levels off | −0.012 ± 0.016 | levels off, sensitive to the probe | does not hold |
| Fashion-MNIST | −0.000 ± 0.006 | levels off | −0.039 ± 0.036 | keeps declining | holds |
| CIFAR-100 | −0.003 ± 0.003 | levels off | −0.004 ± 0.013 | levels off | does not hold |

P1 holds on every data set and on every probe set. On CIFAR-10 the new probe sets read "keeps declining" at `a = 1/2`, and
P2 holds there.

## 16. Shared weights in part of the network (2026-12-26)

Written after the results of §7, §13 and §14, the test split, and 338 of the 360 runs of §15 were seen, and before
any run below. The test split is not opened again. Accuracy here is validation accuracy, and the paper says so.

**Why.** The paper locates the loss of ranking FF near the input but never acts on it. If that location matters, then
giving shared pair weights to the first blocks alone should recover most of what shared weights in every block achieve,
and giving them to the same number of last blocks should not.

**What was already seen.** At the final ranking checkpoints of §15 (L = 64, `a = 1`, ten seeds) we recomputed CUE with
shared weights in one eighth of the blocks. No network was trained this way.

| Data | ranking | first 8 | last 8 | all |
|---|---|---|---|---|
| CIFAR-10 | 0.827 | 0.901 | 0.827 | 0.919 |
| CIFAR-100 | 0.730 | 0.806 | 0.731 | 0.825 |
| Fashion-MNIST (four seeds) | 0.641 | 0.815 | 0.641 | 0.848 |

This concerns utilization at a fixed state. It does not show that training this way improves accuracy, which is the
question here. CUE did not order networks at different states by accuracy (§13), so a negative answer is possible.

**Rules.** `shared_first_ffa` and `shared_last_ffa` use q(m̄) in the first or last L/8 blocks and q(m_j) in all others.
No block receives a derivative of a later score. They lie between ranking FF (no shared block) and collaborative FF
(all blocks). The choice of one eighth comes from the block analysis in the paper and is not tuned.

**Runs (R4).** L = 64, `a = 1`, width 128, 50 epochs, the four rules, new seeds 10–19. Every rule is trained at the
same rates, namely those selected earlier at L = 64 for ranking and for collaborative FF: 3 and 10 on both CIFAR data sets, and
10 on Fashion-MNIST, where the two agree. There is no selection, 200 runs in total.

**Reading rules.** Validation accuracy at epoch 50, averaged over the rates within each seed, paired by seed, 95% t
intervals. Let G, F and E be the gain over ranking FF of all blocks shared, the first eight and the last eight.

| Rule | Holds on a data set if the interval of |
|---|---|
| **P1.** The first eighth recovers more than half of the gain. | F − G/2 lies above 0 |
| **P2.** Position matters, not only the number of blocks. | F − E lies above 0 |
| **P3.** The last eighth recovers less than half of the gain. | G/2 − E lies above 0 |

- The rules are applied only where the interval of G lies above 0. Otherwise there is no gain to recover, and that is reported.
- A seed counts only if all its runs finished. With fewer than eight complete seeds a data set is undecided.
- The paper says that the location of the loss predicts where shared weights help only for data sets on which P1, P2
  and P3 all hold. If they fail, it reports that recovering utilization in this way did not recover accuracy.
- Each rate alone and the CUE of the trained networks are reported beside this without a rule.

Tables: `docs/experiment_design/make_placement_tables.py`, written before the runs.

## 17. Aligned updates, and width 512 (2026-12-26)

Written after §15 was complete and before any run of §16 or of this section. Validation accuracy only.

**Question.** CUE compares the update of a block with the task gradient at the same length. Does closing that gap during
training improve accuracy? The comparison with aggregate BP does not answer this, because BP also changes the length of
every update.

**Rules.** At each minibatch let d_j be the collaborative gradient and b_j the task gradient of block j. `aligned_ffa`
updates with ‖d_j‖ b_j/‖b_j‖ in every block. This is the update that defines Ω, so CUE is one on the minibatch while
Ω keeps its value at that state. `aligned_first_ffa` and `aligned_last_ffa` do this in the first or the last L/8 blocks and
use d_j elsewhere. These rules need backpropagation. They are probes of the measure, not proposals for local learning.

**What was already seen.** CUE at the final collaborative checkpoints of §15 (L = 64, ten seeds) if the blocks in question were aligned:

| Data | `a` | collaborative | first 8 | last 8 |
|---|---|---|---|---|
| CIFAR-10 | 1 | 0.864 | 0.912 | 0.865 |
| Fashion-MNIST | 1 | 0.808 | 0.890 | 0.808 |
| CIFAR-100 | 1 | 0.749 | 0.858 | 0.749 |
| CIFAR-10 | 1/2 | 0.702 | 0.851 | 0.702 |
| Fashion-MNIST | 1/2 | 0.602 | 0.869 | 0.602 |
| CIFAR-100 | 1/2 | 0.648 | 0.863 | 0.648 |

We also know that BP at its own rate exceeds collaborative FF at L = 64 on CIFAR-100 and, at `a = 1/2`, on all three data sets.

**Runs (R5).** L = 64, width 128, 50 epochs, `a ∈ {1/2, 1}`, three data sets, collaborative FF and the three aligned rules,
seeds 10–19, 240 runs. The rate is the one selected at L = 64 for collaborative FF: 0.3 at `a = 1/2` and 10 at `a = 1`. This favors
collaborative FF. There is no selection.

**Reading rules.** Validation accuracy at epoch 50, paired by seed, 95% t intervals, per data set and `a`.

- **U1.** Aligning every block improves on collaborative FF: the interval of the difference lies above 0. The paper then says that
  utilization at a fixed update length matters for accuracy in that setting. Otherwise it says that it did not.
- **U2.** Position matters: the first eight blocks aligned minus the last eight has an interval above 0. Applied only where U1 holds.
- With fewer than eight complete seeds the setting is undecided. The share of the gain that the first eight blocks recover is reported
  without a rule. All six settings are reported.

**Width (R4 at width 512).** The four rules of §16 on CIFAR-10 at width 512, L = 64, `a = 1`, seeds 10–19, at the two rates selected in §13 for
L = 64 (1 for collaborative and 30 for ranking FF), 80 runs. P1–P3 of §16 are applied without change. This checks whether §16 depends on the width.

**Order.** §16 first, then R5 at `a = 1/2`, R5 at `a = 1`, and width 512. A stage that did not finish is reported as such.

Tables: `docs/experiment_design/make_placement_tables.py`, written before the runs.
