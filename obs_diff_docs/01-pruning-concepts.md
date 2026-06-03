# 01 · Pruning Concepts: Unstructured, N:M Semi‑Structured, Structured + the OBS‑Diff Theory

This document answers **"what is structured, unstructured and semi pruning"** and explains the
theory the repo implements. Everything here maps directly to code discussed in
[03-code-walkthrough.md](03-code-walkthrough.md).

---

## 1. What "pruning" means

A neural net layer is a weight matrix `W` (shape `[out_features, in_features]` for `nn.Linear`).
**Pruning** sets some entries of `W` to exactly `0` so the model does less work / takes less memory.
The fraction of zeros is the **sparsity ratio** `S` (e.g. `S = 0.5` ⇒ half the weights are 0).

Two things vary between pruning methods:

1. **The pattern** of which weights are zeroed — this is *granularity* (unstructured / N:M / structured).
2. **The criterion** for *which* weights to drop and whether/how to *compensate* the survivors —
   this is where Magnitude, Wanda, SparseGPT, and **OBS‑Diff** differ.

OBS‑Diff is about the **criterion** (a good Hessian‑based one), and it supports **all three granularities**.

---

## 2. The three granularities

### 2.1 Unstructured pruning
Zero out **individual weights** anywhere in the matrix, in any pattern.

```
W (dense)              W (50% unstructured)
■ ■ ■ ■                ■ 0 ■ 0
■ ■ ■ ■        →       0 ■ 0 ■
■ ■ ■ ■                ■ ■ 0 0
■ ■ ■ ■                0 0 ■ ■
```

- **Pros:** finest granularity ⇒ best quality at a given sparsity. Shapes are unchanged.
- **Cons:** the zero pattern is irregular, so a normal dense GEMM still touches every element.
  You get **no wall‑clock speedup** on ordinary hardware without a specialized sparse kernel; the
  win is mostly memory (if stored sparse) and a research‑clean measure of redundancy.
- In OBS‑Diff this is `--sparsity_type unstructured`.

### 2.2 N:M semi‑structured pruning (a.k.a. "semi")
In every contiguous group of **M** weights, exactly **N** are forced to zero. The repo supports
**2:4** and **4:8** (both = 50% sparsity, hence `main.py` asserts `sparsity_ratio == 0.5`).

```
2:4 pattern  (in each block of 4, 2 are zero)
[ ■ 0 ■ 0 ][ 0 ■ ■ 0 ][ ■ ■ 0 0 ] ...
```

- **Pros:** This is the pattern NVIDIA Ampere+ "**2:4 Sparse Tensor Cores**" accelerate directly —
  a genuine ~**1.2–2×** GEMM speedup with hardware support, while keeping a regular layout.
  The paper measures ~**1.23×** per‑block speedup for 2:4 (Table 5).
- **Cons:** the rigid "2 of every 4" rule is less flexible than unstructured, so quality at 50% is
  a bit lower than unstructured at 50% — but OBS‑Diff keeps it close.
- In OBS‑Diff this is `--sparsity_type 2:4` (or `4:8`), `--sparsity_ratio 0.5`.
- **Mechanism in code:** identical to unstructured, except the saliency threshold is computed
  *within each block of M columns* and the N lowest‑saliency weights per block are masked
  (`prunen`, `prunem` arguments). See `OBS_Diff.fasterprune`.

### 2.3 Structured pruning
Remove **entire structural units** — whole columns/neurons of an FFN, or whole **attention heads** —
so the layer literally becomes smaller (`[out, in] → [out, in']`).

```
Structured FFN: drop neuron #2 entirely (a whole column of W_up and row of W_down)
W_up:  keep cols {0,1,3}   W_down: keep rows {0,1,3}
```

- **Pros:** the remaining matrices are **smaller dense matrices**, so you get a **real speedup on
  any hardware** with no special kernels, plus real parameter/FLOP reduction. The paper reports
  `#Params` and `TFLOPs` dropping (e.g. SD3.5‑Large 30% structured ⇒ 8.06B→6.54B params, −28% TFLOPs).
- **Cons:** coarsest granularity ⇒ removing a whole head/neuron destroys more at once, so it is the
  hardest to do without quality loss. It also **changes layer dimensions**, which ripples into the
  model config and any code that hard‑codes shapes (this is the big FLUX.2 headache — see doc 04/05/06).
- In OBS‑Diff this is `--sparsity_type structured` with `--prune_method OBS-Diff-Structured`.
- OBS‑Diff structures two things:
  - **FFN neurons** — remove the least‑salient inner‑dim columns of the down‑projection (`ff.net.2`),
    and the matching output channels of the up‑projection (`ff.net.0.proj`).
  - **MHA heads** — remove the least‑salient attention heads (groups of `head_dim=64` consecutive
    input channels of the output projection `attn.to_out.0`), and the matching output rows of
    `to_q/to_k/to_v` (and the added‑modality projections).

| | Unstructured | N:M (2:4) | Structured |
|---|---|---|---|
| Unit removed | single weight | N‑of‑M weights | head / neuron |
| Shape changes? | no | no | **yes** |
| HW speedup w/o special kernel | none | none | **yes** |
| HW speedup w/ kernel | needs sparse kernel | **2:4 tensor cores** | n/a |
| Quality at equal sparsity | best | middle | hardest |
| Export/inference difficulty | trivial | trivial | invasive |

---

## 3. Optimal Brain Surgeon (OBS) — the criterion OBS‑Diff revives

All three granularities share the same engine: a **layer‑wise reconstruction** objective solved with OBS.

### 3.1 The layer‑wise objective
For each linear layer `l`, find a pruned `Ŵ` (at target sparsity `S`) that keeps the layer's *output*
as close as possible to the original, given the real input activations `X`:

```
argmin_Ŵ  ‖ W·X − Ŵ·X ‖²₂      s.t.  sparsity(Ŵ) = S          (paper Eq. 1)
```

This is *not* "keep the biggest weights" (that's Magnitude). It is "keep the output the same", which
needs the input statistics `X` — hence **calibration data**.

### 3.2 The OBS closed form
A 2nd‑order Taylor expansion of that squared error around the current weights gives the
**Hessian** `H = 2·X·Xᵀ` (shape `[in, in]`). OBS then has a closed form for *which* weight to drop and
*how to update the rest to compensate*:

```
saliency  L_q = w_q² / (2·[H⁻¹]_qq)          ← cost of removing weight q (per row)
update    δw  = −(w_q / [H⁻¹]_qq) · H⁻¹_{:,q} ← optimal nudge to the surviving weights
```
(paper Eq. 2). Intuition:

- `[H⁻¹]_qq` measures how "supported" weight `q` is by correlated inputs. A weight that is large but
  highly correlated with others (cheap to compensate) can be *less* salient than a small lonely one.
  Magnitude pruning ignores this; OBS captures it. That's why OBS‑Diff beats Magnitude/Wanda,
  especially at high sparsity.
- After zeroing `q`, **all other weights in that row are adjusted** (`δw`) so the layer output barely
  moves. This *error compensation* is the secret sauce. (`--no_compensate` turns it off, for ablation.)

### 3.3 Why a fixed pruning order + Cholesky (the SparseGPT trick)
Naively, every time you delete a weight you must re‑invert `H` (O(d³)) — impossible for `d=3072`.
SparseGPT's insight: if you fix the column‑processing order, the inverse‑Hessian updates become a
single **Cholesky factorization** of `H⁻¹`, processed left‑to‑right in blocks. OBS‑Diff reuses this
(`torch.linalg.cholesky` in `fasterprune` / `struct_prune`). So the whole layer is pruned in one pass
over its columns with no repeated inversion.

---

## 4. What OBS‑Diff adds for *diffusion* models

Classic OBS/SparseGPT was built for one forward pass (LLMs). A diffusion model runs the **same
weights `T` times** along a denoising trajectory. Three adaptations make OBS work here.

### 4.1 Timestep‑Aware Hessian (the headline idea)
The input activations `X` to a layer are **different at every denoising step `t`**. Naively you'd just
sum them all. But errors injected **early** (large‑noise steps) **compound** through every later step,
so early steps matter more. OBS‑Diff therefore builds a **weighted** Hessian over the whole trajectory:

```
H_l = 2 · Σ_{t=1..T} α_t · E[ X_{l,t} · X_{l,t}ᵀ ]                       (paper Eq. 5)
```

with a per‑step weight `α_t`. The winning schedule is **logarithmic decrease** — high weight on the
earliest step, decaying smoothly:

```
α_t = α_min + (α_max − α_min)/ln(T) · ln(T − t + 1)                       (paper Eq. 4)
```

In the code this becomes `timestep_weight` (a length‑`T` numpy array, built in `main.py`), and the
forward hook scales each step's activation by `√α_t` before adding it to `H` (so `X·Xᵀ` picks up
the factor `α_t`). Strategies available: `uniform`, `linear_increase/decrease`,
`log_increase/decrease`. Ablation (paper Table 6): `log_decrease` (0.6438) > `linear_decrease` >
`uniform` (0.6355) > `log_increase` > `linear_increase`. **Defaults used everywhere:
`log_decrease`, `α_min=0.8`, `α_max=1.2`.**

> Subtlety the code handles: the Hessian is accumulated as a **running weighted average** so it stays
> numerically well‑scaled regardless of how many steps/samples you feed. See `add_batch` in doc 03.

### 4.2 Module Packages (group‑wise sequential pruning)
Pure SparseGPT calibrates layers strictly one at a time, re‑running the network for each. For a
diffusion model "re‑run the network" = "run a full `T`‑step denoising sweep" — prohibitively slow if
done per layer.

OBS‑Diff groups layers into **Module Packages** and calibrates a whole package with **one** denoising
sweep over the calibration set, hooking all of the package's layers at once. Two definitions:

- **Basic Unit** — layers whose inputs are mutually independent in a single forward pass and can be
  pruned together (e.g. `to_q`, `to_k`, `to_v` all read the same normalized hidden state).
- **Module Package** — one or more Basic Units, pruned & calibrated collectively.

The network is updated **between** packages (sequential, like SparseGPT) but held **static within** a
package during data collection. This recovers most of SparseGPT's accuracy while cutting the number of
denoising sweeps from "#layers" to "#packages". `--num_pruned_groups` (default 4) sets how many
packages; the paper shows quality is **insensitive** to this number, so it's purely a memory↔time
knob (Table 7: more packages = less peak memory but more total time).

The repo's `group_modules_with_parallelism()` encodes the Basic‑Unit rules:
```
{to_q, to_k, to_v, add_q_proj, add_k_proj, add_v_proj}   # all QKV projections
{to_out.0, to_add_out}                                    # both attention outputs
{ff_context.net.0.proj, ff.net.0.proj}                    # both FFN up-projections
{ff.net.2, ff_context.net.2}                              # both FFN down-projections
```

### 4.3 Joint‑Attention RRF (MMDiT‑specific, structured only)
In MMDiT *joint attention*, image and text tokens are concatenated, share one set of heads, but are
then split back to **two** output projections (`to_out.0` for image, `to_add_out` for text). So one
head gets **two** importance rankings — one per modality. OBS‑Diff fuses them with
**Reciprocal Rank Fusion**:

```
S_RRF(j) = 1/(k + rank_A(j) + 1) + 1/(k + rank_B(j))      (paper Eq. 8, k≈60)
```

The fused score gives a single head ordering, and then the *whole* output projection is updated with
its full Hessian. This is implemented in `OBS_Diff_Structured_Joint_Attn` and only matters for
**structured** pruning of attention heads. (Unstructured/semi don't need it.)

---

## 5. How the three granularities map onto the OBS engine

| Granularity | Saliency unit | Code path |
|---|---|---|
| **Unstructured** | per weight `w_q` → `w_q²/(2[H⁻¹]_qq)` | `OBS_Diff.fasterprune` with `prunen=prunem=0` |
| **N:M semi** | per weight, but masked **within each M‑block** | `OBS_Diff.fasterprune` with `prunen=N, prunem=M` |
| **Structured FFN** | per neuron = Σ over the column: `Σ_k (W²)_{:,q} / [H⁻¹]_qq` | `OBS_Diff_Structured.struct_prune` (`headsize=1`) |
| **Structured MHA** | per head = Σ over the head's `head_dim` columns, ranked, RRF‑fused across modalities | `OBS_Diff_Structured_Joint_Attn.struct_prune` (`headsize=64`) |

For structured pruning the saliency is **aggregated over the whole unit** (paper Eq. 6/7) instead of
per‑weight, and after selecting the unit to drop, the same OBS compensation updates the survivors.

---

## 6. One‑paragraph mental model

> OBS‑Diff runs the diffusion model on ~100 calibration prompts, and while it runs it watches the
> input activations of every target linear layer at **every** denoising step. It blends those
> activations into a per‑layer **Hessian**, weighting early (high‑impact) steps more. Then, layer by
> layer (in grouped "packages"), it uses the OBS closed form to delete the least‑salient
> weights / neurons / heads and nudge the survivors to keep each layer's output almost unchanged —
> all with **no gradients and no fine‑tuning**. The same engine produces unstructured, 2:4, or
> structured models depending only on how "the unit to delete" is defined.

Next: [02-how-to-run.md](02-how-to-run.md) for the exact commands, or
[03-code-walkthrough.md](03-code-walkthrough.md) to see this theory in the source.
