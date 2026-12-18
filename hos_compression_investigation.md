# Compressing HOS statistics for weak-lensing NPE — and the simulation-budget question

**Status:** investigation write-up (2026-07-08). One claim (objective vs. architecture) has a
decisive test running; that section is marked *open* and will be updated.

## TL;DR

- Feeding HOS to the density estimator has three variants; only *how the 941-D vector is reduced*
  differs. **Raw-into-the-flow underperforms (~1200), an end-to-end embedding reaches ~1666, a
  separate learned MLP compressor gets only ~879.**
- The right way to reduce HOS is an **embedding that is part of the density estimator**
  (end-to-end), *not* a separate learned compressor. That embedding is trained on the NDE's
  (fixed) training set, so it carries **no separate compression simulation budget** — the approach
  is **budget-independent**.
- A **separate learned MLP compressor** (the CNN-mirror setup) is the *wrong* tool for HOS: it is
  both **sim-hungry** (FoM rises with budget, and it's data-limited, not epoch-limited) **and lossy**
  (caps ~879, far below the end-to-end 1666).
- So HOS's real advantage over a CNN is not a *cheaper* learned compressor — it's **needing no
  learned compressor at all**. On the CNN's compressor-budget axis, HOS sits **flat at ~1666**
  while the CNN climbs 493 → 1707.
- *Why* the separate MLP compressor fails: **the frozen/separate structure**, not the objective or
  the architecture. A VMIM (flow-objective) separate compressor (574) is no better than MSE (634) —
  both far below the jointly-trained embedding (~1700). The reduction must be trained *with* the flow.

---

## 1. Setup and the three variants

Every HOS run feeds the **same analytical HOS+Scattering statistics** — a ~941-D vector, computed
from a convergence map with **zero simulations** (it's an analytic function of the map). What
differs is only how that 941-D vector reaches the conditional MAF that estimates p(Ω_m, S_8 | ·).
All numbers are seed-averaged, calibrated (TARP/SBC), at the full budget (~10k holdout maps for the
NDE), on the challenge holdout.

| # | Path to the posterior MAF | Reduction | FoM |
|---|---|---|---|
| 1 | raw 941-D → MAF | none | ~1130–1215 |
| 2 | raw 941-D → **embedding** (→8–128-D) → MAF, trained **end-to-end** | learned, *inside* the NDE | **~1666** |
| 3 | raw 941-D → **separate `StatsCompressor` MLP** (→8-D), frozen → MAF | learned, *separate* stage | **~879** |

The neural reference: a CNN (EfficientNetV2-S) compresses the **maps** → 8-D with a regression
objective, then the same MAF → **~1707**.

## 2. Finding 1 — raw HOS needs reduction, but it should live *inside* the NDE

Variant 1 (raw 941-D straight into the MAF) is the *worst* (~1200): the masked-autoregressive flow
cannot digest a 941-D conditioning vector with its small per-transform nets. Adding a jointly-trained
**embedding** (variant 2) that maps 941-D → a compact learned feature lifts it to **~1666** — a
learned dimensionality reduction is *needed*, and it recovers essentially the neural CNN's number.
Crucially, this embedding is **part of the flow** (its parameters are optimised together with the
MAF on the posterior `log_prob`), not a separate model.

## 3. Finding 2 — a *separate* learned compressor is sim-hungry AND lossy

Variant 3 is the two-stage setup that mirrors the CNN pipeline: train a compressor
(`StatsCompressorNoPatch`: stats→8-D + a regression head), freeze it, then train a fresh MAF on its
8-D output. This is the object whose **simulation-budget dependence** we can scan the way the CNN
budget scan does (budget limits only the compressor; the NDE always gets the full holdout).

Results (real `StatsCompressor`, correct noise/mask/aug, NDE = same `build_flow` MAF the CNN uses):

| budget (compressor sims) | 30 epochs | 150 epochs | CNN |
|---|---|---|---|
| 100  | 266 | (batch bug) | 493 |
| 1000 | 266 | **263** | 996 |
| 5000 | 634 | **629** | 1460 |
| 20200| 879 | — | 1707 |

Two conclusions:

- **Data-limited, not epoch-limited.** 150 epochs ≈ 30 epochs at every budget (263≈266, 629≈634).
  Training longer does nothing; the compressor needs more *simulations*. So the rising curve is real.
- **Lossy.** Even at full budget it caps at ~879 — far below the end-to-end embedding's 1666 and the
  CNN's 1707. A small MLP + separate regression loses ~half the constraining power.

So the separate compressor is a bad tool for HOS on *both* axes: it needs sims (like the CNN) and
it's lossy (unlike the CNN).

## 4. Finding 3 — the winning approach is budget-independent

The key realisation: **variant 2's embedding is part of the density estimator.** "Raw stats →
embedding → MAF" *is* "raw stats → NDE." It is trained only on the NDE's (fixed) training set, so
there is **no separate compression stage and no separate compression budget.**

Therefore, on the CNN's compressor-budget axis:

- **CNN** must spend simulations learning EfficientNet to compress the maps → its FoM **rises
  493 → 1707** as the compressor budget grows.
- **HOS (variant 2)** spends **zero** simulations on compression (the statistics are analytic and
  the NDE ingests them directly) → its FoM is **flat at ~1666**, independent of any compressor
  budget.

This is HOS's structural advantage: not a cheaper learned compressor, but **no learned compressor
required.** Both approaches still need the NDE's training set; the CNN needs that *plus* a
compressor budget.

## 5. Why the separate MLP compressor underperforms — the frozen/separate structure, not objective or architecture

Naively, "the CNN uses a regression/MSE objective and reaches 1707, so MSE is fine" suggests the
problem is our MLP *architecture*. The evidence points the other way:

- The end-to-end embedding (variant 2) is a **plain MLP with ~310k parameters** (941→256→256→8) and
  reaches **1666**.
- The `StatsCompressor` (variant 3) is a **plain MLP with ~1.0M parameters** (941→512→512→512→8) and
  reaches only **879**.

The *bigger* MLP does *worse*, and a bare MLP is clearly enough architecture (it hits 1666). So
architecture is not our ceiling. That leaves two candidates: the training **objective**
(Gaussian-NLL/MSE proxy vs. the flow `log_prob`) and the **structure** (separate-and-frozen vs.
jointly-trained end-to-end). Variants 2 vs 3 confound both, so we ran the decisive test — the *same*
`StatsCompressor` MLP trained with `use_flow=True` (a flow / VMIM objective) instead of MSE, still
separate and frozen.

**Verdict (VMIM test, budget 5000): it is the structure, not the objective.**

| separate compressor, budget 5000 | FoM |
|---|---|
| MSE objective | 634 |
| VMIM (flow) objective | **574** — no better than MSE |
| *end-to-end embedding (same data)* | *~1700* |

Swapping the proxy objective for the posterior objective did essentially nothing (634 → 574); a
frozen separate MLP lands at ~600 **regardless of how it is trained**, while the *jointly*-trained
embedding reaches ~1700. So the decisive factor is **end-to-end co-adaptation** — letting the
reduction be shaped by the flow it feeds — not the loss and not the network. (This overturned our own
leading hypothesis, which had favoured the objective.)

**Why does a frozen compressor work for the CNN, then?** Because EfficientNet is powerful enough to
reach *near-sufficiency on its own*, so freezing it costs little (1707). A small MLP on a stat vector
cannot — frozen, it collapses the 8-D; only joint training with the flow recovers it. The portable
lesson: **for HOS the reduction must be trained *with* the estimator** — i.e. the in-NDE embedding
(variant 2), which is exactly the budget-independent approach. A separate HOS compressor is the wrong
tool for *any* objective.

## 6. Implication

For HOS you should **not** build a learned compressor at all. Use the analytical statistics with a
density estimator adapted to high-D vectors (an in-NDE embedding, variant 2) — it matches the CNN's
constraining power (~1666 vs 1707) and is **simulation-budget-independent**. The whole
"compression simulation budget" question, which is central for the CNN, is essentially **moot for
HOS**: there is nothing to budget. The separate-compressor route (variant 3) is a detour that is
both sim-hungry and lossy.

## 7. Method notes

- NDE throughout: `cosmoford.models_nopatch.build_flow` (nflows MAF), context_dim 8 for the
  compressed variants, hidden_dim 64 — the same estimator the CNN pipeline uses (it uses
  n_transforms 4; the compressed-HOS tests used 5, otherwise identical). The NDE is *not* a
  confound in the variant-3 underperformance.
- Calibration by TARP + hand-rolled SBC (Talts/`sbi` ranks); FoM = 1/√det Cov(Ω_m, S_8), seed-median
  reported (robust to degenerate/over-confident flows, which a `--collapse_ceiling` guard drops).
- "Compressor sims" = `max_train_samples` on `neurips-wl-challenge-flat` (train); the NDE always
  trains on the full holdout — the exact CNN budget mechanism.

## 8. Open items

- The VMIM vs MSE test (§5) — decides objective vs. structure.
- The strictly-compression-free NDE: getting raw 941-D *directly* into a suitable flow (no embedding)
  to ~1666. Variant 2 already delivers the budget-independent 1666; this is a further refinement.

## 9. Pushing the FoM: statistics + NDE search (2026-07-09)

An overnight search (`scripts/hos_nde_search.py`) maximised *calibrated* FoM over 6 stat combos × an
NDE grid (MAF/NSF, depth/width/embedding/dropout), **no separate compressor** — the budget-independent
arm. Ranking gated on TARP+SBC. Findings:

- **Best calibrated: wide-SNR HOS+Scat + a deep MAF (t8/h128) = ~1624** (20-seed, 500-epoch, TARP
  0.038, SBC 0.01/0.03), up to ~1677 with the emb-128 flow. Matches the CNN's 1707 within seed noise
  (±170). Ablation directions help marginally and stay calibrated: wide-SNR + PS ≳ plain HOS+Scat
  (screen 1600 vs 1543).
- **NSF spline flows are a trap.** They reach far higher *raw* FoM (up to 2392) but are systematically
  **overconfident** (SBC≈0, TARP 0.05–0.07), and this survives every regularisation tried (dropout to
  0.3, weight-decay, 5 bins, shallow/narrow nets). The extra FoM is miscalibration, not information;
  affine MAF stays calibrated. Judge on calibration, never FoM alone.
- **Not undertraining.** 500 epochs ≈ 250 epochs (1624 vs 1615) — ~1650 is the *genuine* calibrated
  ceiling, not an optimisation artefact.
- **Conclusion.** The calibrated HOS ceiling (~1650) matches the neural CNN (1707) and is **not cleanly
  beatable with statistics + NDE alone** — consistent with ~1650–1700 being the information ceiling of
  the noisy maps at this budget. HOS is *sufficient*, from analytical statistics with no compressor
  budget. (This is a stronger claim than a fragile "beat": HOS saturates the available information.)
