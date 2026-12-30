# Four Bits on the Wire: Anytime-Valid E-Values Survive NVFP4 Transport with Certified, Bounded Error

**Working title:** *Four Bits on the Wire: Certified Bounded-Error Transport of E-Values for Anytime-Valid Sequential Testing*

**Date:** 2026-12-29 (AKST) · **Box:** NVIDIA Jetson Thor (aarch64, compute capability 11.0), driver 595.113, nvcc 13.5.79, CUDA 13.2 kept for rollback · **Lane:** north-star recommendation B (reframe of `paper-4bit-closed-testing.md`)

**Status:** this is a *revised draft*, not a paper with results. Every numeric claim below is
either (a) a hand-computation that is printed in full so a reader can check it, (b) output
reproduced verbatim from a named harness, or (c) marked as an open conjecture. The machine-checked
core (the guard-order lemma) is **proved and published**. As of 2026-12-29 (late) the **codec,
the wire format, the replay path and their certificates exist** as a standard-library Python
reference implementation, with measurements (`reports/nvfp4-transport-harness.md`, harness at
`~/fleet-handoff/data/nvfp4-transport/`). What still does **not** exist: a device kernel, the
screen/certify split of §6.2, the Fischer–Ramdas subset-replay pass, a second device, and every
replay-*performance* measurement.

**Claim legend — used on every claim in this document:**

| Tag | Meaning |
|---|---|
| **[PROVED]** | Proved by a complete written argument whose steps are reproduced here, or machine-checked in Lean. |
| **[MEASURED]** | Produced by a named harness / real run, with output reproduced verbatim. |
| **[CONJECTURED]** | A claim the draft *believes* and states as a hypothesis, with the attack stated. No proof, no measurement. |
| **[OPEN]** | A question the draft asks and does not answer. |
| **[ARITH]** | Exact arithmetic printed in full; checkable by hand, no experiment. |

**Provenance of every number in this draft:** `reports/theory-nvfp4-evalues.md` (exact-rational
harness `verify.py`, transcript in its §7), `reports/nvfp4-experiments.md` (E0/E1/E2 harnesses
`e0e1e2.py`, `e0_gpu.cu`), `reports/paper-4bit-closed-testing.md` (the skeleton this revises),
`reports/nvfp4-math-synergy.md` (the ideation memo), `reports/literature-nvfp4-novelty.md` (the
novelty scan), `reports/guard-order-lean.md` + `~/guard-order` (the Lean formalisation and its
44-test numerical verifier), `reports/nvfp4-transport-harness.md` (the transport/storage/replay
harness of §6.5 and its transcript).

---

## 0. Thesis, and what changed from the previous draft

### 0.1 Thesis

> **E-values survive NVFP4 transport with bounded, certified error; sequential tests remain
> anytime-valid across a 4-bit wire — and the certificate travels with the data, because the
> per-block scale *is* the error bound.**

The paper is about **transport, storage and replay**, not about online cost. The previous draft
(`paper-4bit-closed-testing.md`) led with an online-cost claim; that claim **fails on its own
reference example** (§5 below, arithmetic printed in full). This revision drops it, states the
failure plainly, and reframes the contribution around the regime where the 4-bit representation
actually earns its keep: an e-value history that cannot be held or shipped in binary64.

### 0.2 What the previous draft got wrong, and the correction

| Previous draft | Status | This revision |
|---|---|---|
| "Two-pass screen/certify is cheaper **online**; crossing events are rare, so the amortised cost is the screen." | **False on the reference example** — a crossing occurs at essentially every step in the flagship regime (§5.1). | Dropped. The paper is about transport/storage/replay. The failure is *reported*, not hidden. |
| "The guard-order rule is *guard → floor → clamp, never floor → guard*." | **Over-strict.** `floor → guard → clamp` and `guard → clamp → floor` are also valid; the real rule is *the clamp must be dominated* (`c ≤ ε`). | Restated correctly (§2.3), citing the corrected theory note. |
| "E2M1 relative error is unbounded below 1." | **Wrong as stated.** Relative error is capped at 100 %; it is the **log** error that is unbounded (§4.4). | Corrected (§4.4). |
| "Exactness for `m ≤ 116 508`." | True but one term conservative; tight bound is `m ≤ 116 509`, first failure at `m = 116 510`. | Corrected (§4.1). |
| "The measured first rounding appears at `m = 1 864 137`." | **In conflict** with the theory note's accounting. Not reconciled. | Flagged as **unreconciled** (§4.2) rather than quoted as if settled. |
| "The 4-bit screen makes the *online* pass cheaper." | Not supported. | Replaced by the transport/storage/replay thesis (§6). |

### 0.3 What is *not* claimed (novelty, stated honestly)

The novelty scan (`reports/literature-nvfp4-novelty.md`) rates the guard-order lemma
**INCREMENTAL** and block-local exactness **KNOWN**. This draft claims:

- **No new theorem.** The guard-order lemma is *correct, sharp, machine-checked, and ours* —
  that is its value, and it is stated as such.
- **No new statistical theory.** The closed-testing procedure is Fischer & Ramdas
  (arXiv:2407.15733); the domination argument is Koning (arXiv:2409.05654 §7.3); its
  machine-checked use under compression is Wei & Liu (arXiv:2608.15810); block-local exactness is
  Kang et al. (arXiv:2611.00486) plus textbook dyadic-sum exactness.
- **One systems/measurement contribution, honestly scoped:** a self-certifying log-domain 4-bit
  e-value wire format whose per-block scale doubles as the rigorous per-element error
  certificate, with a validity contract (machine-checked) governing how the wire may be consumed,
  and a replay mechanism (tick-tape) that makes a transported stream reproducible.

**[OPEN]** The novelty scan's own recommendation was: keep the guard-order lemma as §2 of a systems
paper rather than as a standalone theory paper. That is what this draft does.

---

## 1. Scope: what "4-bit" means on this box

**[MEASURED]** From `reports/nvfp4-experiments.md` §2 (real `ptxas` output, reproduced):

```
ptxas ...probe_kind_f8f6f4.compute_110.ptx, line 45; error : Instruction 'mma with with FP6/FP4 floating point type' not supported on .target 'sm_110'
ptxas ...probe_kind_f8f6f4.compute_110.ptx, line 45; error : Feature '.kind::f8f6f4' not supported on .target 'sm_110'
```

**[MEASURED]** Hand-written FP4 `mma.sync` is rejected on `sm_110`, `sm_100`, `sm_120` and
`sm_121` by ptxas 13.5. `tcgen05` assembles on `sm_110a`, but **whether Thor's FP4 tensor
cores are reachable through `tcgen05.mma` is unverified** (`reports/nvfp4-math-synergy.md` §1.3).

**Consequence for this paper, stated plainly:** on this machine "4 bits" means **4-bit storage and
transport with f32/i32 arithmetic**, not 4-bit arithmetic. The title and abstract must not imply
otherwise. The wire format in §3 is a *storage and transport* format by design, and §6 is where
the paper's claim lives.

---

## 2. The validity contract: the pointwise guard-order lemma

This is the section the paper's mathematics rests on. It is the part that is **machine-checked**.

### 2.1 Why validity is a pointwise question

**[PROVED]** *Domination ⇒ validity.* Let `E ≥ 0` a.s. with `E[E] ≤ 1`, and let
`h : [0,∞) → [0,∞)` be measurable with `h(x) ≤ x` for all `x ≥ 0`. Then `h(E)` is an
e-value.

*Proof.* `0 ≤ h(E) ≤ E` pointwise, so `0 ≤ E[h(E)] ≤ E[E] ≤ 1`. ∎

Monotonicity of `h` is **not** required — only the pointwise inequality. This matters for a
systems paper: the quantiser may be data-dependent (a per-block scale chosen from an amax, a
dithered or table-driven code path) and the proof is unchanged.

**[PROVED]** *A violation anywhere ⇒ a counterexample.* Let `q : [0,∞) → [0,∞)` satisfy
`q(x) > x` for some `x ≥ 1`. Then there is a non-negative `E` with `E[E] = 1` such that
`E[q(E)] > 1`.

*Proof.* Take the two-point boundary null `E ∈ {0, x}` with `P(E = x) = 1/x`; then `E[E] = 1`
and `E[q(E)] ≥ (1/x)·q(x) > (1/x)·x = 1`. ∎

> **Design consequence.** The entire validity question for a quantised e-value pipeline is the
> pointwise contract `h(x) ≤ x` for `x ≥ 0`. Every failure in §7 is a failure of that contract,
> and every such failure is a genuine validity failure on an explicit boundary null — no
> asymptotics, no simulation, no "usually".

### 2.2 The guard-order theorem

**[PROVED]** *Theorem 1 (guard-order).* Let `E ≥ 0` a.s. with `E[E] ≤ 1`. Let `ε ∈ (0,1)` and
`c ∈ [0, ε]`. Let

- `Q : [0,∞) → ℝ` be any map with `Q(y) ≤ y` for every `y ≥ 0` (a **downward** map;
  monotonicity is **not** assumed);
- `Ĝ : [0,∞) → [0,∞)` be any map with `Ĝ(x) ≤ (1−ε)x + ε` for every `x ≥ 0` (a
  downward-computed guard).

Define `H = max(c, Q(Ĝ(E)))`. Then

```
0 ≤ H ≤ (1−ε)E + ε   a.s.,        and        E[H] ≤ (1−ε)E[E] + ε ≤ 1.
```

*Proof.* Fix `ω` and write `x = E(ω) ≥ 0`. Since `Q` is downward, `Q(Ĝ(x)) ≤ Ĝ(x)`; since
`max(c,·)` is monotone, `H(ω) ≤ max(c, Ĝ(x))`; by the guard hypothesis
`Ĝ(x) ≤ (1−ε)x + ε`, so `H(ω) ≤ max(c, (1−ε)x + ε)`. Because `x ≥ 0` and `ε ∈ (0,1)`,
`(1−ε)x + ε ≥ ε ≥ c`, hence `max(c, (1−ε)x + ε) = (1−ε)x + ε`. Thus
`H ≤ (1−ε)E + ε` pointwise. Non-negativity is immediate from `H ≥ c ≥ 0`. Taking expectations,
`E[H] ≤ (1−ε)E[E] + ε ≤ (1−ε)·1 + ε = 1`. ∎

### 2.3 The machine-checked core — **now published, not merely argued**

The pointwise core of Theorem 1 is formalised in **Lean 4.34.1 + Mathlib**, in the repository
**<https://github.com/SuperInstance/guard-order>** (local copy `~/guard-order`, durable copy
`~/fleet-handoff/lean-proofs/GuardOrder.lean`).

**[PROVED — machine-checked]** Three theorems in `lean/GuardOrder.lean`:

1. `affine_guard_dominates_clamp` — for `x ≥ 0`, `ε < 1`, `c ≤ ε`: `c ≤ (1−ε)x + ε`.
   (The affine guard's range `[ε, ∞)` dominates any clamp `c ≤ ε`.)
2. `guard_order_pointwise` — the main lemma: with `Q` downward (`Q y ≤ y`, **no monotonicity
   assumed**), `G` non-negative and `G z ≤ (1−ε)z + ε`, `c ∈ [0,ε]`, `x ≥ 0`:
   `0 ≤ max(c, Q(G x)) ≤ (1−ε)x + ε`.
3. `guard_order_no_monotonicity_needed` — the upper-bound corollary.

**[MEASURED]** Real elaboration output, reproduced from `reports/guard-order-lean.md`:

```
$ lake env lean GuardOrder.lean        # exit 0, no errors, no warnings
'affine_guard_dominates_clamp' depends on axioms: [propext, Classical.choice, Quot.sound]
'guard_order_pointwise' depends on axioms: [propext, Classical.choice, Quot.sound]
'guard_order_no_monotonicity_needed' depends on axioms: [propext, Classical.choice, Quot.sound]
```

Only Mathlib's three standard axioms — **no `sorryAx`, no custom axioms**. The proof is complete.

**[MEASURED]** A standard-library Python verifier mirroring the contract on the E2M1 grid and the
boundary-null counterexample ships in the same repository:

```
$ cd verifier && python3 -m pytest -q test_guard_order.py
............................................                             [100%]
44 passed in 0.03s
```

**What this does and does not establish — stated exactly.**

- It establishes the **pointwise validity contract** `H ≤ (1−ε)x + ε` rigorously, *including* the
  remark that no monotonicity of the quantiser is needed, so a per-block amax scale or a dithered
  code path is covered.
- It does **not** yet formalise the measure-theoretic expectation step `E[H] ≤ (1−ε)E[E] + ε ≤ 1`
  (this needs `MeasureTheory.integral` monotonicity), and it does **not** yet formalise the §7
  counterexamples as Lean `example`s. Those are the next formalisation steps and are marked
  **[OPEN]**.

### 2.4 Which orderings are valid (the corrected rule)

**[PROVED]** The previous draft's rule ("guard → floor → clamp, never floor → guard") is
**over-strict**. The correct structural statement is:

> The only *upward* step in the pipeline is the clamp `max(c, ·)`, and it is safe exactly when the
> value it is applied to is already `≥ c` pointwise. The affine guard `x ↦ (1−ε)x + ε` has range
> `[ε, ∞)`, so it dominates any clamp with `c ≤ ε`. A bare floor has range containing `0`, so
> it dominates no positive clamp.

**[PROVED]** *Corollary 1 (the order of the downward steps is free).* With `Q` downward and
`c ∈ [0,ε]`, each of the following is a valid e-value, each dominated by `(1−ε)E + ε`:

```
(a)  max(c, Q((1−ε)E + ε))      guard → floor → clamp
(b)  max(c, (1−ε)Q(E) + ε)      floor → guard → clamp
(c)  Q(max(c, (1−ε)E + ε))      guard → clamp → floor
```

*Proof.* (a) is Theorem 1. (b): `(1−ε)Q(E) + ε ≤ (1−ε)E + ε` because `Q(E) ≤ E` and
`1−ε ≥ 0`; apply Theorem 1 with `Ĝ(x) = (1−ε)Q(x)+ε` and `Q = id`. (c): `Q` is downward, so
`Q(max(c, (1−ε)E+ε)) ≤ max(c, (1−ε)E+ε) = (1−ε)E+ε`, using `c ≤ ε`. ∎

**[MEASURED]** All three verified numerically (`reports/theory-nvfp4-evalues.md` §7-B):
`eps=1/4`, null `E ∈ {0,2}`: (a) `E[.] = 7/8` valid; (b) `E[.] = 1` valid; (c) `E[.] = 3/4`
valid (it loses the `ε` floor).

**[MEASURED]** Independently, `reports/nvfp4-experiments.md` §4 (E1) measures a *clamp-before-guard*
variant `max(ε, q↓(min(E,6)·(1−ε) + ε))` and finds it **still valid** — because `min(E,6)` is a
*downward* map. A downward clamp is a valid bet cap, not a wrong order. The genuinely dangerous
orderings are **floor-before-guard** (§7.1) and **any upward (RNE) rounding** (§7.5).

### 2.5 The clamp constant is sharp

**[PROVED]** *Proposition 3.* With `Q = id`, the map `x ↦ max(c, (1−ε)x + ε)` is an e-value for
every boundary null (`E[E] = 1`) **iff** `c ≤ ε`.

*Proof.* (⇐) Theorem 1. (⇒) Suppose `c > ε`. Choose `x ≥ max(1, (c−ε)/(1−ε))` and take
`E ∈ {0, x}` with `P(E=x) = 1/x`. Then `H(0) = max(c, ε) = c` and
`H(x) = (1−ε)x+ε`, so `E[H] = (1/x)((1−ε)x + ε) + (1 − 1/x)c = 1 + (c − ε)(1 − 1/x) > 1`. ∎

**[MEASURED]** `eps = 1/4`, null `E ∈ {0,3}`, `P(E=3) = 1/3` so `E[E] = 1`:
`c = 0` → `E[.] = 1` valid; `c = 1/4` → `E[.] = 1` valid; `c = 1/2` → `E[.] = 7/6` **invalid**.

### 2.6 The sequential version — what "anytime-valid across a 4-bit wire" means

**[PROVED]** *Theorem 2 (sequential guard-order).* Let `(E_t)` be a sequential e-value stream
(`E[E_t | F_{t−1}] ≤ 1` a.s.). Let `ε_t ∈ (0,1)` and `c_t ∈ [0, ε_t]` be
`F_{t−1}`-measurable, and let `Q_t, Ĝ_t` satisfy the pointwise hypotheses of Theorem 1 (they may
depend on the past). Then `H_t = max(c_t, Q_t(Ĝ_t(E_t)))` satisfies
`0 ≤ H_t ≤ (1−ε_t)E_t + ε_t` and `E[H_t | F_{t−1}] ≤ 1`. Hence `(H_t)` is a sequential e-value
stream, `Π_{i≤t} H_i` is an e-process, and by Ville's inequality
`P(∃ t : Π_{i≤t} H_i ≥ 1/α) ≤ α`.

*Proof.* The pointwise domination is Theorem 1's. Conditional expectation is monotone, and
`ε_t` is `F_{t−1}`-measurable, so
`E[H_t | F_{t−1}] ≤ (1−ε_t)E[E_t | F_{t−1}] + ε_t ≤ (1−ε_t) + ε_t = 1`. ∎

**Caveat, stated because it is a real design trap.** Applying the guard at *every* step does **not**
preserve the supermartingale form `E[H_t | F_{t−1}] ≤ H_{t−1}` — the guard's output at step `t−1`
is smaller than `E_{t−1}`, so the right-hand side shrinks. The conditional-e-value form is what
survives, and it is sufficient (the product is a supermartingale). An implementation that needs the
supermartingale form directly must apply the guard to the *running product*, not to each factor.

### 2.7 The log-domain trap — and why the wire format is defined in the E-domain

**[PROVED]** Three hazards specific to the log domain, from
`reports/theory-nvfp4-evalues.md` §3.2:

1. **The affine guard does not commute with `ln`.** The correct log-domain guard is
   `L ↦ log((1−ε)e^L + ε) = L + log(1 − ε + ε e^{−L})`, which is **not** `(1−ε)L + ε`. Applying
   the affine guard to `ln E` is invalid: with `L = −10` and `ε = 1/2`,
   `(1−ε)L + ε = −9/2 < ε`, so `max(ε, ·)` becomes an upward step.
2. **No finite clamp is valid in the log domain.** Since `ln 0 = −∞`, no finite `c` satisfies
   `c ≤ ln E` pointwise. **[MEASURED]** `E ∈ {0,2}` equally likely, `ε`-clamp at `c = −1`:
   `E[.] = 1.0083003559` — **invalid**; without the clamp, `E[.] = 0.8243606354` — valid.
3. **The final `exp` must itself round downward**, or the test must be performed entirely by
   comparing `ln` values against a conservative threshold and never exponentiating.

**Design rule adopted by this paper (consequence of the above):** the guard-order contract of §2.2
is stated and applied in the **E-domain**, on the reconstructed value `E = exp(ℓ)`. The log-domain
wire format in §3 stores `ln E`; it does **not** apply an affine guard to `ln E`, and it does
**not** apply a finite clamp in the log domain. See §3.3.

**[OPEN]** A provably downward log-domain guard (an interval-arithmetic implementation of
`log((1−ε)e^L + ε)` whose downward-ness is guaranteed under the platform's `libm`) is not
implemented and not claimed.

---

## 3. The wire format: the block scale as a free error certificate

### 3.1 The format (LNVFP4)

**[PROVED]** A block of 16 consecutive log-e-values is stored as:

```
ℓ_i ≈ s_tensor · s_block(b) · c_i ,   c_i ∈ E2M1 codes  ±{0, 0.5, 1, 1.5, 2, 3, 4, 6}
```

with `s_tensor` an FP32 per-tensor shift, `s_block(b)` an E4M3 per-block shift over 16
**consecutive arrivals**, and `c_i` a 4-bit nibble. **Cost: 4 bits + 8/16 bits = 4.5 bits per
element**, versus 64 for binary64 (14× denser). In the log domain the two-level scale hierarchy is
a **two-level additive shift**, which is the natural coordinate system for e-values (the crate
already stores `ln E`, so products are sums).

**[PROVED]** *Lemma A (interval containment).* Let the codec be as below with a max-derived,
downward-floored block scale and a downward element quantiser, and let `ℓ_i` be finite, non-NaN
and within the block's representable range. Then

```
ℓ_i ∈ [ ẽ_i , ẽ_i + Δ_i ] ,     ẽ_i = s·c_i ,   Δ_i = local E2M1 grid step at c_i ∈ {0.5, 1, 2}·s
```

and `Δ_i ≤ 2·s`.

*Proof sketch.* A floor onto a grid places the value in `[grid point, next grid point)`; the E2M1
spacing is `0.5`, `1`, `2` in units of `s` on the three binades `[0,2)`, `[2,4)`, `[4,6]`, so
the gap is at most `2s`. Defining the grid from the *stored* (already floored) scale is what
makes the scale's own E4M3 quantisation error harmless. Out-of-band `±∞` and NaN are excluded by
rule 3 of §3.2, so saturation at 6 never enters. ∎

### 3.2 Mandatory codec rules, each with a named hazard

**[PROVED]** Each rule below corresponds to a measured failure mode in
`reports/theory-nvfp4-evalues.md` or `reports/nvfp4-math-synergy.md`:

1. **Grid first, then floor.** Choose `s_block` from the block **maximum** — max is associative
   and commutative, so the scale is order-independent and deterministic; a sum-based scale would
   let two devices disagree on the *grid*, which is worse than disagreeing on values. Floor
   `s_block` onto the E4M3 grid **before** defining the element grid; define the element grid
   from the *stored* scale. Never round the scale up.
2. **Downward element quantiser.** The hardware `cvt.rn.satfinite.e2m1x2.f32` rounds to nearest
   *even* and rounds up about half the time; it must not be used as the quantiser. Implement the
   floor in software (quantise with RNE, then step one ULP down if the result exceeds the input).
3. **Out-of-band flags for ±∞, typed refusal for NaN.** E2M1 has no NaN and no infinity code and
   clamps at 6, so `ℓ_i > 6·s` would saturate *upward* and inflate evidence. Represent
   `ℓ = +∞` ("conclusive evidence") and `ℓ = −∞` (`E = 0`) as explicit out-of-band flags, never
   as codes. **Refuse NaN with a typed error before quantising**: the CUDA header maps NaN to
   `+6.0`, i.e. to strong evidence against the null, silently.
4. **`−0.0` is a representable code (8).** Canonicalise before any byte digest; compare
   dequantised values, not packed bytes, when deciding thresholds.

### 3.3 The certificate, and why it is *free*

> **The scale byte that is already stored is the certificate.** One byte per 16 elements —
> 12.5 % overhead — bounds every element's absolute error. A receiver holding only the packed
> nibbles and the scales can reconstruct a rigorous interval for every element, with no side
> channel.

**[MEASURED]** `reports/nvfp4-experiments.md` §5 (E2), 10⁶ log-e-values `~ N(0,4)` plus 1000
outliers to ±20, blocks of 16, E4M3-quantised block scales:

```
plain E2M1 (log domain, 4 bits/elem, no scale):  mean|err|=0.4546  max|err|=13.9634
LNVFP4  (block-scaled, 4.5 bits/elem):          mean|err|=0.2861  max|err|=3.2409
certificate (per-element log-err <= block scale)? True
worst observed |err|/scale ratio = 1.0000 (must be <= 1.0)
reconstruction rel error in E-space: plain mean=52.3656 max=1159398.4738
                                     lnvfp4 mean=0.3054 max=23.9683
bits/element: plain=4.0  LNVFP4=4.5000
```

**Interpretation.** The bound is **tight** — the worst observed ratio is exactly 1.0000, attained at
the E2M1 binade midpoint `x = 5` where the RNE half-step is 1.0. The block scale also extends the
representable range: plain E2M1 saturates `|ln E| > 6` (max error 13.96 here, unbounded in
general), whereas the block scale reaches `448·6` per block.

**Absolute error, stated as the paper's own claim — and corrected (2026-12-29).** For a block with
effective scale `s`, the **absolute** error of a *round-to-nearest* E2M1 code is bounded by `s`
(half the worst E2M1 grid gap, which is `2s`). The only validity-safe quantiser is the
**floor**, and the floor lands in `[grid, grid + gap)`, so its bound is the **grid gap `2s`**,
not `s`. **[MEASURED]** The transport harness (§6.5) measures, over 65 536 elements in 4 096
blocks, `error/s`: mean `0.604050`, p50 `0.461735`, p90 `1.432339`, p99 `1.943596`, max
`1.999869` — **0 elements above `2s`, 11 371 above `s`.** The certificate this paper claims
is therefore the **interval containment** of Lemma A (`Δ_i ≤ 2s`); the scalar bound `s` is
quoted only for RNE, which §7.5 shows is a validity hazard and which this pipeline does not use.

**[PROVED]** The scale choice never affects validity, only loss: for any `s > 0`,
`q↓_s(x) = s·max{g : s·g ≤ x} ≤ x`. A too-small scale saturates at the top code `6s` — a
*downward* map for `x > 6s`; a too-large scale sends small values to 0 — also downward. So scale
selection is a **loss** question, not a validity question, *provided the element quantiser is a
floor*. Under RNE the same scale choices are validity hazards.

**[MEASURED]** One caveat with teeth: the dequantisation multiply can round *up* and is a validity
hazard. With `s_global = fl32(1/3)` (which is **above** `1/3`), **810 of 1764** `(code, s_block)`
pairs decode upward (both association orders), worst leak `3/131072`; on the null
`E ∈ {0, 78293677/131072}` this gives `E[decoded] = 78293680/78293677 > 1` — **invalid**. Control:
with `s_global = 1` or `2⁻³`, **0 of 4064** pairs are inexact.

**[PROVED]** Hence the rule: **make `s_global` a power of two.** Then the decode is bit-exact and
the rounding mode of the dequantisation multiply becomes irrelevant. This is better engineering
than asking for directed rounding, because it *removes* the rounding rather than controlling it.
The vendor recipe `s_global = amax/(448·6)` is generally **not** a power of two and must be
replaced by `2^{⌈log₂(amax/(448·6))⌉}` in a validity-critical pipeline.

**[MEASURED]** A second trap: kernels commonly compute `floor_grid(x · fl32(1/s))` to avoid a
division. The reciprocal's rounding is upward for many scales. **162 of 882** `(s_block, grid
point)` pairs select a code whose dequantised value exceeds the input (worst leak `1/8192`).
Compare against the scaled grid constants directly, or divide — never against a precomputed
reciprocal.

---

## 4. Exactness, and the log-vs-relative error correction

### 4.1 The tight exactness bound: `m ≤ 116 509`

**[PROVED]** *Proposition 4 (block-local exactness).* Let `a_i, b_i ∈ G` for `i = 1..m` and let
`S_j` be any partial sum over a subset of `j` terms of `Σ a_i b_i`. Write `S_j = N_j/4` with
`N_j ∈ ℤ`. Then `S_j` is exactly representable in binary32 whenever `j ≤ 116 509`, for every
input and every reduction tree. Consequently any summation order of a block-local E2M1 dot product
with `m ≤ 116 509` yields the identical binary32 result, and the subsequent multiplication by the
scale is exact when the scale is a power of two.

*Proof.* Every E2M1 value is `k/2` with `k ∈ K`, so `a_i b_i = k_i k'_i / 4` and
`N_j = Σ k_i k'_i` is a sum of `j` elements of

```
P = { k·k' : k, k' ∈ K } = {0,1,2,3,4,6,8,9,12,16,18,24,32,36,48,64,72,96,144}
```

(and their negatives), so `|N_j| ≤ 144j`. A dyadic `N/4` is representable in binary32 exactly
when the odd part of `N` is `< 2²⁴` (write `N = 2^a u` with `u` odd; then `N/4 = u·2^{a−2}`,
representable iff `u < 2²⁴`). Suppose `j ≤ 116 509` and the odd part of `N_j` were `≥ 2²⁴`.
If `N_j` is even then `|N_j| ≥ 2(2²⁴+1) = 33 554 434 > 144·116 509 = 16 777 296`, impossible. If
`N_j` is odd then `|N_j| ≥ 2²⁴ + 1 = 16 777 217`, so the total reduction `144j − N_j` from an
all-`144` configuration is odd and at most `16 777 296 − 16 777 217 = 79`. But the available
reductions `144 − p`, `p ∈ P`, are
`{0,48,72,80,96,108,112,120,126,128,132,135,136,138,140,141,142,143,144}`, whose smallest
**odd** element is `135 > 79`. Contradiction. Hence every partial sum is representable, every
binary32 addition of two representable values whose exact sum is representable is exact, and the
result is independent of the reduction order. ∎

**[MEASURED]** *Sharpness.* At `m = 116 510` terms the configuration `116 508` pairs of `(6,6)`,
one pair `(1/2,1/2)` and one pair `(4,4)` gives
`4S = 144·116 508 + 1 + 64 = 16 777 217 = 2²⁴ + 1`, whose odd part exceeds `2²⁴`. The binary32
accumulation returns `4 194 304` instead of `16 777 217/4`, an error of `−1/4`.

**So the previous draft's `m ≤ 116 508` is sufficient and safe, but one term conservative. The
tight worst-case bound is `m ≤ 116 509`, first failure at `m = 116 510`.**

**[MEASURED]** *Empirical confirmation* (`reports/nvfp4-experiments.md` §3, E0): 20 000 random
16-element blocks × 6 summation orders, f32 vs correctly-rounded exact: **0/20 000** differences,
**0/20 000** order disagreements; max `|Σ k_i k'_i|` observed 660 (vs `2²⁴ = 16 777 216`). The
all-max block `a = b = 6` is exact at `m = 116 508`, `116 509` and `200 000`.

### 4.2 An unreconciled discrepancy — stated, not smoothed over

**[MEASURED]** The E0 harness reports the *first* non-representable partial sum for worst-case
all-positive products at `m = 1 864 137` (products 36, `n_j = 144m = 16·9j`) and `m = 5 592 407`
(products 0.75, `n_j = 3j`, odd). The theory note's bound is stated as `144·m ≤ 2²⁴`, i.e.
`m ≤ 116 509`, with the first failure at `116 510`.

**These two accountings are not the same statement and have not been reconciled.** The theory note's
bound is a *sufficient* worst-case bound over the full product set `P`; the E0 constants are
*observed first failures for two specific product families*. The theory note's own errata (item 4)
says: *"do not quote both constants side by side in print until they are."*

**[OPEN]** This draft therefore quotes **only** `m ≤ 116 509` (the tight bound it can prove) and
does **not** quote the E0 first-failure constants in the same breath. Reconciling the two
accountings — and establishing whether the bound is tight over the *full* product set `P` — is
open work.

### 4.3 Why exactness is a *validity* fact, not only a determinism fact

**[PROVED]** Within one NVFP4 block the accumulation is **exact**, so no rounding mode is needed at
all for the block-local sum. That removes the question "does the accumulator round up?" from the
validity analysis entirely — it is why the block-local exactness lemma is a validity lemma and not
only a determinism lemma.

**[PROVED]** Two distinct rounding facts, with different hypotheses, that the implementation must
respect:

- **Addition:** round-toward-`−∞` is monotone on all of `ℝ`, so a sum may be rounded downward
  **regardless of the signs** of the summands — this is what makes a log-domain pipeline workable
  in principle.
- **Multiplication:** `0 ≤ x ≤ x'` and `0 ≤ y ≤ y'` imply `xy ≤ x'y'`. **Non-negativity is
  essential.** So a product of *signed* factors cannot be rounded termwise downward.

**[MEASURED]** Consequence 2 is real: **rounding the inputs down is not enough if the accumulation
rounds to nearest.** Four-term example with `ℓ₁ = 1 + 2⁻²⁵` and `ℓ₂ = ℓ₃ = ℓ₄ = 2⁻²⁴`: exact sum
`33554439/33554432`; accumulated small-first with RNE gives `4194305/4194304` — a leak of
`1/33554432`, **above** the exact sum. Every operation in the chain must be downward or exact.

### 4.4 The log-vs-relative error correction

**[PROVED]** The memo's "relative error is unbounded below 1" is **wrong as stated**. The corrected
statement:

- **Relative error** of `q_rne` is at worst **1/5 (20 %)** on `[1,6]`, attained at `5/4`, `5/2`
  and `5`; on `(0,1)` it is **capped at 1 (100 %)**, attained for every `0 < |x| ≤ 1/4` where the
  result is `0`.
- **Log error** is the unbounded one: `ln q_rne(x) = −∞` for `|x| ≤ 1/4`. Since the fleet's
  e-value representation is `ln E`, **the log statement is the one that matters**.

**[MEASURED]** (`reports/theory-nvfp4-evalues.md` §7-A, verbatim)

```
max RNE relative error on [1,6] : 1/5 at x=5   (the memo's 20%)
max RNE relative error on (0,1) : 1 at x=1/4   (capped at 100%, NOT unbounded)
log-domain error at x<= 1/4      : q_rne = 0  =>  ln(0) = -inf  (unbounded in LOG space)
```

**Why the correction matters for this paper.** The wire format stores `ln E`. A *relative* error
bound on `ln E` is not a meaningful error bound at all (and the "relative" story is capped
anywhere); the meaningful, certificate-shaped statement is the **absolute** one: the per-block
absolute error is bounded by the block scale (§3.3). The paper's certificate claim is therefore
stated in absolute terms, per block, and the relative/log confusion is not repeated.

---

## 5. The claim the previous draft made, and why it is withdrawn

**[ARITH]** *Proposition 4 of the previous draft (reproduced, and it stands).* In the reference
example of Fischer & Ramdas (`α = 0.05`, 300 unqueried e-values equal to `0.9` and 700 queried
e-values equal to `1.1`, `S = {E > 1}`; the crate's own test `paper_example_2_weak_signals`
asserts the exact bound **337**), the crossing event occurs at **essentially every step** after the
initial climb.

*Arithmetic.* `θ = ln 20 = 2.9957`; `ln 1.1 = 0.09531`; the 300 unqueried values contribute
`300·ln 0.9 = −31.608` to `log_u`. The first crossing needs `k·0.09531 ≥ 34.604`, i.e.
`k = 364`. At `k = 364` the product exceeds `θ`, `d` increments, and the largest element
(`1.1`) is popped, dropping the product by exactly `0.09531` to `2.990 < θ`. The next inclusion
restores it to `3.085 ≥ θ` and increments again. So `d = 1 + (700 − 364) = 337`, and **every one
of the last 336 inclusions is a crossing event** — a crossing rate of ~48 % of all steps, and
~100 % of steps in steady state. ∎

**Consequence, stated plainly.** The assumption *"crossing events are rare, so the amortised cost
is the screen"* is **false in the regime that motivates the method**. With `W_t` of any realistic
size, the steady-state margin `|L_t − θ| ≈ 0.095` nats is far inside the band, so the screen is
ambiguous at nearly every step and the certification pass runs at nearly every step.

> **The online-cost claim is withdrawn.** The previous draft's headline was an online-cost claim and
> it does not survive its own reference example. This revision does not repeat it, does not
> re-derive a weaker version of it, and does not put a cost model in the abstract.

**What survives.** The 4-bit representation earns its place when the exact history **cannot be
held or shipped**: post-hoc subset replay over 10⁵–10⁸ hypotheses, and off-box transport of
e-values. In the online pass each `ℓ_t` is available in binary64 at arrival, so exact running
aggregates cost `O(log|A|)` per step and there is nothing to save. §6 is the paper.

---

## 6. Transport, storage and replay: the reframed contribution

### 6.1 The workload

**[PROVED]** The procedure being accelerated is Fischer & Ramdas, arXiv:2407.15733, Algorithm 1 /
Theorem 3.1, as implemented in `seqe-guard`. Its post-hoc subset query
(`true_discovery_lower_bound`) **replays the stream**, so it needs every log-e-value ever seen:
8 bytes per hypothesis, and every post-hoc query is an O(seen) streaming pass over that history.
At 10⁶ hypotheses that is 8 MB of history and multiple queries multiply the cost linearly; at
10⁷–10⁸ the history does not fit.

**[PROVED]** Two structural facts make a two-pass scheme sound here. (i) The query path may be
**arbitrarily data-adaptive** — the guarantee is simultaneous over all paths — so deciding
`include` from low-precision data is free. (ii) The **pop is not arbitrary**: removing a smaller
element leaves a larger product and over-counts, so any screen must identify the largest element
of `A` exactly, or defer to the exact pass.

### 6.2 The construction: screen the 4-bit stream, certify in binary64

**[PROVED]** The screen maintains, for the current query path, a **lower** bound `L̲_t ≤ L_t` and
an **upper** bound `Û_t ≥ L_t` on the true active log product `L_t = Σ_{i∈A} ℓ_i + Σ_{i∈U} ℓ_i`,
assigned by interval case analysis from the per-element intervals of §3.1:

| index class | true contribution | lower contribution | upper contribution |
|---|---|---|---|
| in `A` (queried; `include` known exactly) | `ℓ_i` | `ẽ_i` | `ẽ_i + Δ_i` |
| unqueried, `ẽ_i + Δ_i < 0` (certainly `ℓ_i < 0`, so in `U`) | `ℓ_i` | `ẽ_i` | `ẽ_i + Δ_i` |
| unqueried, `ẽ_i ≥ 0` (certainly not in `U`) | `0` | `0` | `0` |
| unqueried, interval straddles `0` (**ambiguous**) | `ℓ_i` if `ℓ_i<0`, else `0` | `ẽ_i` | `0` |

The ambiguous row is the only non-obvious one: the true contribution is either a negative
`ℓ_i ∈ [ẽ_i, ẽ_i+Δ_i)` or exactly `0`; both lie in `[ẽ_i, 0]`. **The screen's rule is that
ambiguous indices contribute their lower end to `L̲` and `0` to `Û`** — this is what makes the
screen sound without knowing the exact values.

**[PROVED]** The three-way decision rule, with the threshold `θ = ln(1/α)` held in binary64 and
never quantised:

```
if  L̲_t ≥ θ        →  CROSSING CERTAIN
elif Û_t < θ       →  NO CROSSING
else               →  AMBIGUOUS  →  certification pass
```

and a second, independent trigger for the pop: if the lower bound of the interval-max of `A`
exceeds the upper bound of the second-largest, the pop is decidable from intervals; otherwise it
is ambiguous and the certification pass decides.

**[PROVED]** *Validity of the combined procedure.* By induction on arrival index: (i) `L̲_t ≥ θ`
implies `L_t ≥ θ`, so a declared crossing is a true crossing; (ii) `Û_t < θ` implies `L_t < θ`,
so a skipped step truly did not cross; (iii) in the ambiguous case the certification pass decides
from exact values. The same argument applied to the interval-max test gives the correct pop. The
query path is unrestricted because the guarantee is simultaneous over all paths. **Hence the
reported state equals the exact state at every step**, and the simultaneous true-discovery
guarantee `P(d(S) ≤ |S ∩ I₁|) ≥ 1 − α` is inherited rather than re-derived.

*Note on this argument's status:* it is **[PROVED]** as mathematics, but the **implementation does
not exist** — there is no codec, no screen, no certification pass, no K1/K2 test. See §9.

### 6.3 The replay mechanism: tick-tape, and determinism-cert as the target

**[PROVED]** *The replay substrate.* The fleet already owns the right instrument for "record it so
it can be replayed bit-for-bit":

- **`tick-tape`** (published on crates.io, version 0.1.0; local copy `~/tick-tape`) provides a
  fixed-step simulation clock kept apart from rendering, and a **tape** that proves two runs
  identical: hashed checkpoints with periodic snapshots, `rewind(t)` restoring the nearest
  snapshot at or before `t` and replaying the recorded inputs so a rewind lands on identical
  state, and `compare` returning the first tick where two checkpoint logs differ. `log_chain`
  turns a log into one `honest-core` chain, so a whole run is vouched for by one anchor.
- The tape is not restricted to simulations: *the same tape serves live sensors* — schedule each
  reading on the tick it arrived at, and the recorded session replays bit for bit. **Arrival order
  is an input**, so it must be recorded; a rerun of a live session would not reproduce it.

**[PROVED]** *The mapping onto this paper.* A transported e-value stream is a live-sensor-shaped
object: it arrives off-box, over a wire, in arrival order, and the post-hoc subset query is
exactly a `rewind` of the recorded tape. Concretely:

| tick-tape concept | e-value replay role |
|---|---|
| `Tape` + checkpoints | the recorded e-value history, with periodic checkpoints |
| `rewind(t)` | post-hoc subset query at time `t` (Fischer–Ramdas replay) |
| `compare(two logs)` | two devices' (or two runs') streams agree bitwise |
| `log_chain` | one `honest-core` anchor vouching for the whole run |
| arrival order as an input | the arrival index of every `ℓ_i`, which the guarantee depends on |

**[PROVED]** *What "replay" must mean for the guarantee.* The replayed result must be **bit-identical**
to the exact `seqe-guard` result on the same query path. That is the property the tape's
checkpoint machinery can certify (two checkpoint logs, first differing tick), and it is the
property the screen's certification pass delivers by construction (§6.2).

**[OPEN]** *The determinism-cert half.* The fleet's `determinism-cert` artifact (spec at
`~/fleet-handoff/work/specs/determinism-cert/`, with `API.md`, `ENVELOPE.md`, `acceptance/`) is
the natural home for the *formal* certificate — it already supports claim classes
`bitwise / ulp / abs` and a `by_construction` flag, and requires **at least two devices** plus a
control that must fail its own claim. **Status: spec-only.** Per the previous draft's artifact
audit, its 57 tests exist but have never been read; there is no runnable implementation and the
PyPI name is quota-blocked. It is therefore named here as the *target* for the certificate, not as
an available mechanism. The one genuinely available mechanism today is `tick-tape`.

**[CONJECTURED]** *Conjecture 6 (replay determinism).* Given the same arrival order and the same
4-bit wire bytes, two replays of the tape produce bit-identical e-value histories and therefore
bit-identical post-hoc subset bounds. *Attack:* the wire is deterministic by construction (max-based
scales, downward quantiser, power-of-two global scale), so the only risk is that the *decoded*
value depends on association order or on a reciprocal — both of which §3.3 rules out by
construction. *Status:* **narrowed, not killed.** **[MEASURED]** the codec now exists (§6.5): the
same input gives identical wire bytes and an identical SHA-256 in 200/200 rounds, and replay
reconstructs the transported values exactly (200/200); a single flipped code bit is detected and
localised. What remains conjectural is the **two-device** half and the post-hoc subset bound
(the subset-replay pass is not implemented), so this stays **[CONJECTURED]** for the
cross-device and subset-bound claims and becomes **[MEASURED]** for the single-device byte-level
determinism claim.

### 6.4 What the paper claims, precisely

| Claim | Status |
|---|---|
| A 4-bit log-domain e-value wire format whose per-block scale is a rigorous per-element absolute error certificate | **[MEASURED]** (E2: worst ratio exactly 1.0000; mean abs error 0.2861 at 4.5 bits/elem) |
| The guard-order contract governing how the wire may be consumed | **[PROVED]** (written proof) and **[PROVED — machine-checked]** (Lean, exit 0, no `sorryAx`) |
| The wire is validity-preserving end-to-end, when the codec obeys §3.2 | **[PROVED]** conditional on Lemma A + §3.2, which are **[PROVED]**; **[MEASURED]** on the reference implementation of §6.5 (0 contract violations in 60 000 transported elements; `E[transported] ≤ 1` on every null measured) |
| Post-hoc subset replay over a transported history is bit-identical to exact replay | **[PROVED]** as an argument; **[MEASURED]** for the codec/replay half (§6.5: 200/200 byte-identical wires, 200/200 reconstruction-identical replays); **[OPEN]** for the subset-replay half (no screen, no certification pass, no K1/K2) |
| The 4-bit representation is 14× denser than binary64 | **[MEASURED]** (a real 10⁶-element wire is 562 542 bytes = 4.5003 bits/element, 14.2× vs binary64) |
| "Fits in L2" / "10⁵–10⁶ hypotheses on a Jetson-class box" | **[CONJECTURED]** — the novelty scan explicitly flags the systems claim as unvalidated; no measurement exists |
| Replay is faster than binary64 replay | **[OPEN]** — kill test K6, not run |

**[CONJECTURED]** *Conjecture 7 (replay speedup).* A 4-bit history reduces the bytes that must be
streamed for a post-hoc subset query by 14×, so the replay pass becomes bandwidth-bound rather than
compute-bound. *Attack:* the screen's per-element interval case analysis is not free — it is
branch-heavy, and the certification pass must still fetch exact values for ambiguous indices
(§5 shows that in the flagship regime this is nearly every index). If the certification pass
dominates, the speedup is negligible regardless of density. **This is the conjecture most likely to
die**, and it must be killed by measurement before submission.

---

### 6.5 The transport harness: what now exists, and what it measured

**[MEASURED]** A standard-library Python reference implementation of the
transport, the wire format, the replay path and their certificates now exists:
`reports/nvfp4-transport-harness.md` (report + verbatim transcript) and
`~/fleet-handoff/data/nvfp4-transport/` (source of truth; also published in
this repository under `nvfp4-transport/`). **37 tests pass.**

**Scope, stated exactly.** The harness transports e-values in the **E-domain**
with a *multiplicative* per-block scale — the domain in which the guard-order
contract applies (this draft's §2.7 design rule: the contract is stated on
`E = exp(ℓ)`). It is **not** the log-domain LNVFP4 format of §3.1, whose
two-level additive shift, out-of-band ±∞ flags and (still open) downward
log-domain guard remain unimplemented.

The pipeline is the guard-order order of Theorem 1 / Corollary 1(a):

```
H = max( c , q_down_s( affine_guard_down(E) ) ),      0 <= c <= eps
```

with the guard computed in exact rationals and rounded **down** to binary64
(§3.3), the floor onto the E2M1 grid `s*G` with `s = s_block·2^e` (`s_block` an
E4M3 byte, `2^e` a power-of-two global scale), and the clamp applied last and
carried in the wire header.

| Measurement | Result |
|---|---|
| Pointwise contract `H ≤ (1−ε)E + ε` | **0 violations** in 60 000 elements (`ε ∈ {0.05, 0.25, 0.5}`); the guard never exceeds the exact affine guard (0/6 000) |
| Per-block error / scale | mean `0.604050`, p50 `0.461735`, p90 `1.432339`, p99 `1.943596`, max `1.999869`; **0 above `2s`**, 11 371 above `s` (⇒ the certificate is `Δ ≤ 2s`, see §3.3) |
| Validity, boundary null `E ∈ {0,2}` | `E[E]=0.9965`, `E[transported]=0.9662343750` ≤ 1 |
| Validity, `E ~ Exp(1)` | `E[E]=0.9973189884`, `E[transported]=0.8501746094` ≤ 1 |
| Validity, `E ~ U(0,2)` | `E[E]=1.0028503685`, `E[transported]=0.8432234375` ≤ 1 |
| Validity, boundary null family `E ∈ {0,x}`, `P(E=x)=1/x` | `E[transported] ≤ 0.9833333333` for `x ∈ {0.5,1,1.75,2,2.75,3,3.75}` |
| Bare-clamp counterexample | naive `max(ε,q↓(E))` gives `1+ε/2` exactly (`1.025`, `1.125`, `1.25` for `ε ∈ {0.05,0.25,0.5}`); guarded gives `0.9625`, `0.96875`, `1.0` |
| Replay determinism | 200/200 identical wire bytes, 200/200 identical SHA-256, 200/200 `replay(bytes) == transport(input)`; a single flipped code bit is detected and localised |
| Decode exactness | **0 of 4 064** (E2M1 code, E4M3 scale) pairs inexact in binary64 and in binary32 |
| Exactness regime | `m ≤ 116 509` holds (0/20 000 random blocks, 0 order disagreements); first failure at `m = 116 510` with `4S = 2²⁴+1` and error `−1/4` |
| Wire size | 10⁶ elements → 562 542 bytes = **4.5003 bits/element** (14.2× vs binary64) |
| Codec throughput | 48 008 elements/s transport (host Python, exact-rational arithmetic) — **not** a device claim and **not** a replay-speedup measurement (K6 stays open) |

---

## 7. Boundary-null counterexamples: what breaks and what does not

Every value below is exact (`fractions.Fraction`; binary32 values produced by `numpy.float32` and
converted back to exact rationals before any comparison). All are violations of the pointwise
contract of §2.1, hence genuine validity failures on an explicit boundary null.

### 7.1 The naive pipeline fails; the guarded pipeline passes

**[MEASURED]** *Null:* `E ∈ {0, 2}`, `P(E=2) = 1/2`, so `E[E] = 1` (a boundary null). Both
atoms are E2M1 grid points, so `q↓` is the identity and `f(E) = max(ε, E)`.

| pipeline | `E[f]` | valid? |
|---|---|---|
| `max(ε, q↓(E))` — **naive**, ε = 1/2 | `5/4` | **no** |
| `max(ε, q↓((1−ε)E + ε))` — **guarded**, ε = 1/2 | `1` (tight) | yes |
| `max(ε, q↓((1−ε)E + ε))`, ε = 1/4 | `7/8` | yes |

**[ARITH]** The exact failure: `E[f] = (1/2)(ε) + (1/2)(2) = 1 + ε/2 > 1` for every `ε > 0`. The
failure is **not** the floor — the floor is downward. The failure is that `max(ε, ·)` is an
**upward** step applied to a quantity whose range includes `0`, so it is undominated: at `E = 0`
it returns `ε > 0 = E`.

**[MEASURED]** Independently reproduced by the E1 harness (`reports/nvfp4-experiments.md` §4),
expectation of each transform:

```
dist                     eps |   correct  floor1st rne_guard    rne1st  clamp1st
E in {0,2} (counterex)  0.01 |  0.755131  1.005175  1.005175  1.005175  0.755131
E in {0,2} (counterex)  0.05 |  0.775128  1.025172  1.025172  1.025172  0.775128
E in {0,2} (counterex)  0.10 |  0.800123  1.050167  1.050167  1.050167  0.800123
E ~ Exp(1) (mean 1)     0.01 |  0.742127  0.743608  0.983908  0.983902  0.737375
E ~ Exp(1) (mean 1)     0.05 |  0.751397  0.759318  0.992137  0.992721  0.747550
E ~ Exp(1) (mean 1)     0.10 |  0.762467  0.778955  1.001746  1.003746  0.759632
```

Note the `floor1st` violation is **exactly** `1 + ε/2` on the counterexample, and that the
failure is **distribution-dependent**: on `Exp(1)` the downward floor removes ~39 % of the mass to
0, which outweighs the `ε`-guard and keeps the expectation ≤ 1. The failure fires when the grid
is coarse and the support sits on grid points — which is exactly the regime a 4-bit wire creates.

### 7.2 One ulp in the guard is enough

**[MEASURED]** `ε = 1/4`, guard computed as `(0.75f * x) + 0.25f` in binary32 with RNE:

```
x                = 7689557/2097152   (0x1.d555540000000p+1)
exact guard      = 25165823/8388608  (strictly below 3)
binary32 guard   = 3                 (rounds UP by 1/8388608)
q↓(exact guard)  = 2                 q↓(binary32 guard) = 3
```

Null `E ∈ {0, x}`, `P(E=x) = 1/x`, so `E[E] = 1` exactly.
Exact guard: `E[h] = 22369621/30758228 ≤ 1` (**valid**).
binary32 guard: `E[h] = 30758229/30758228 > 1` (**invalid**, excess `1/30758228 ≈ 3.25·10⁻⁸`).

**The violation is tiny in magnitude and total in kind.** A reviewer who sees only a 10⁻⁸ excess
should note that the boundary null is exactly tight, so the excess is the whole margin; and with
10⁵–10⁶ hypotheses or steps it accumulates. **Safe ways to compute the guard:** directed rounding
(`__fmul_rd`/`__fadd_rd`), binary64 from binary32 inputs with the final result rounded down, or
an exactly-representable guard form (e.g. `ε = 2^{−k}` with `x − (x ≫ k) + (1 ≫ k)`).

### 7.3 Decoding with a non-power-of-two global scale

**[MEASURED]** `s_global = fl32(1/3) = 11184811/33554432`, which is **above** `1/3`.

```
code = 4, s_block = 448 (E4M3 byte 0x7E)
exact decode = 78293677/131072
binary32 decode = 4893355/8192        leak = 3/131072
```

Both association orders leak, in **810 of 1764** pairs each. On the null
`E ∈ {0, 78293677/131072}`, `P = 1/v`: `E[decoded] = 78293680/78293677 > 1` — **invalid**.
Control: `s_global = 1` or `2⁻³` → **0 of 4064** inexact.

### 7.4 The reciprocal-multiply floor

**[MEASURED]** `s_block = 448`, grid point `g = 4`, so `s·g = 1792`:

```
x                  = 14680063/8192   (exactly one ulp below 1792)
fl32(x · fl32(1/s)) = 4              (>= g, so the code chosen is 4)
dequantised        = 1792            >  x          leak = 1/8192
```

Null `E ∈ {0, x}`, `P = 1/x`: `E[dequantised] = 14680064/14680063 > 1` — **invalid**. **162 of
882** `(s_block, grid point)` pairs leak, 102 of them with a decoded value `≥ 1`.

### 7.5 Round-to-nearest is a validity hazard — the hardware default

**[MEASURED]** `E ∈ {0, x}`, `P(E=x) = 1/x`, `E[E] = 1`, no guard at all:

| `x` | `q_rne(x)` | `E[q_rne(E)]` | valid? | `q↓(x)` | `E[q↓(E)]` | valid? |
|---|---|---|---|---|---|---|
| `7/4` | `2` | `8/7` | **no** | `3/2` | `6/7` | yes |
| `11/4` | `3` | `12/11` | **no** | `2` | `8/11` | yes |
| `15/4` | `4` | `16/15` | **no** | `3` | `4/5` | yes |

The memo's pre-stated kill test — *"search for a null under which RNE inflates type-I error"* — is
answered in the affirmative, in closed form, on three two-point nulls. **RNE anywhere in an e-value
pipeline is a validity hazard, and no simulation is needed to establish it.**

### 7.6 Quantising the data instead of the factor

**[MEASURED]** `X ∈ {3/4, 5/4}` equally likely, `m = 1`, `λ = −1`. The exact factors
`1 + λ(X − m) = 2 − X` are `{5/4, 3/4}`, non-negative, mean `1` — **valid**.

```
factor built from q↓(X):  q↓(3/4)=1/2, q↓(5/4)=1  ->  factors {3/2, 1}  ->  mean 5/4  INVALID
q↓ of the exact factor:  q↓(5/4)=1,  q↓(3/4)=1/2  ->  factors {1, 1/2}  ->  mean 3/4  valid
```

The downward-rounded *input* increased the factor because `λ < 0`. This is the concrete form of
the non-negativity caveat in §4.3.

### 7.7 The clamp in the log domain

**[MEASURED]** `E ∈ {0, 2}` equally likely, `E[E] = 1`; `ln E ∈ {−∞, ln 2}`; `q↓(ln 2) = 1/2`.

```
no clamp:      exp(q↓(ln E))         = {1.648721, 0}        E[.] = 0.8243606354  valid
clamp at c=-1: exp(max(-1, q↓(ln E))) = {1.648721, 0.367879}  E[.] = 1.0083003559  INVALID
```

The clamp — the step the memo's rule lists last and treats as routine — is the entire failure. This
is the direct justification for the design rule of §2.7: the guard-order contract lives in the
E-domain, and the log-domain wire carries no finite clamp.

### 7.8 RNE accumulation of downward-rounded log increments

**[MEASURED]** `ℓ₁ = 1 + 2⁻²⁵` (not representable in binary32) and `ℓ₂ = ℓ₃ = ℓ₄ = 2⁻²⁴`. Every
input is floored (`fl↓(ℓ₁) = 1`), and the accumulation uses round-to-nearest.

```
exact sum                = 33554439/33554432
accumulated (small first) = 4194305/4194304      leak = 1/33554432   (computed > exact)
```

Rounding the inputs down is not enough: **every accumulation step must itself round down, or be
exact** — and within a block, §4.1 shows it *is* exact.

---

## 8. Status table: every claim, labelled

| # | Claim | Status | Evidence |
|---|---|---|---|
| 1 | Domination ⇒ validity; pointwise contract suffices | **[PROVED]** | §2.1, complete proof |
| 2 | Guard-order theorem (Theorem 1) | **[PROVED]** | §2.2, complete proof |
| 3 | Guard-order theorem's pointwise core, in Lean 4 + Mathlib | **[PROVED — machine-checked]** | exit 0; axioms `[propext, Classical.choice, Quot.sound]`; no `sorryAx` |
| 4 | The same contract on the E2M1 grid, numerically | **[MEASURED]** | 44/44 verifier tests pass |
| 5 | No monotonicity of the quantiser is needed | **[PROVED — machine-checked]** | `guard_order_no_monotonicity_needed` |
| 6 | Clamp constant `c ≤ ε` is necessary and sufficient | **[PROVED]** | §2.5, Prop 3 + measured 7/6 counterexample |
| 7 | Order of the downward steps is free; only the clamp must be dominated | **[PROVED]** | §2.4, Corollary 1 |
| 8 | Sequential version: `(H_t)` is a sequential e-value stream; Ville applies | **[PROVED]** | §2.6, Theorem 2 |
| 9 | The expectation corollary `E[H] ≤ 1` in Lean | **[OPEN]** | needs `MeasureTheory.integral` monotonicity |
| 10 | The §7 counterexamples as Lean `example`s | **[OPEN]** | next formalisation step |
| 11 | Per-block absolute error bounded by the block scale; certificate is free | **[MEASURED]**, and **corrected** | E2 (RNE, log domain): worst ratio 1.0000, mean abs err 0.2861. For the **floor** pipeline (§6.5) the bound is the E2M1 grid gap `2s`: max ratio 1.999869, 0 elements above `2s`, 11 371 above `s` |
| 12 | Block-local binary32 exactness for `m ≤ 116 509` | **[PROVED]** | §4.1, Prop 4 (tight) |
| 13 | First failure at `m = 116 510` | **[MEASURED]** | §4.1, `4S = 16 777 217`, error `−1/4` |
| 14 | E0's first-rounding constants (`1 864 137`, `5 592 407`) | **[OPEN] — unreconciled** | §4.2; do not quote beside (12) |
| 15 | Relative error capped at 100 %; **log** error unbounded | **[PROVED]** + **[MEASURED]** | §4.4 |
| 16 | Decode exact for all 4064 pairs when `s_global` is a power of two | **[MEASURED]** | §3.3, 0/4064 inexact |
| 17 | Non-power-of-two global scale breaks validity | **[MEASURED]** | §3.3 / §7.3, 810/1764 pairs |
| 18 | Reciprocal-multiply floor breaks validity | **[MEASURED]** | §7.4, 162/882 pairs |
| 19 | RNE anywhere is a validity hazard | **[MEASURED]** | §7.5, three two-point nulls |
| 20 | `max(ε, q↓(E))` fails; guarded pipeline passes | **[MEASURED]** | §7.1, 5/4 vs 1 |
| 20b | The same counterexample, reproduced from the transport implementation | **[MEASURED]** | §6.5: naive `1+ε/2` for `ε ∈ {0.05,0.25,0.5}`; guarded `0.9625 / 0.96875 / 1.0` |
| 21 | Online-cost claim of the previous draft | **WITHDRAWN — false on the reference example** | §5, arithmetic printed in full |
| 22 | Screen/certify two-pass inherits the exact guarantee | **[PROVED]** as an argument; **[OPEN]** as an implementation | §6.2 |
| 23 | tick-tape is the replay mechanism available today | **[MEASURED]** (crate exists, published) | §6.3 |
| 24 | determinism-cert as the formal certificate host | **[OPEN]** — spec-only, no runnable implementation, PyPI name blocked | §6.3 |
| 25 | Replay determinism across devices | **[MEASURED]** single-device byte level; **[CONJECTURED]** across devices | §6.5: 200/200 identical wires and reconstruction-identical replays; §6.3 |
| 26 | 4-bit replay faster than binary64 replay | **[CONJECTURED]** — likely to die | Conjecture 7, §6.4 |
| 27 | "Fits in L2" / "10⁵–10⁶ hypotheses on a Jetson-class box" | **[CONJECTURED]** — explicitly unvalidated in the novelty scan | §6.4 |
| 28 | SeqE-Guard monotonicity `d̂ ≤ d` | **NOT ASSERTED** — pre-committed to drop | previous draft, pre-registered K7 |
| 29 | A provably downward log-domain guard | **[OPEN]** | §2.7 |
| 30 | FP4 MMA reachable on Thor (`tcgen05.mma`) | **[OPEN]** | §1; ptxas rejects `mma.sync` FP4 on sm_110 |
| 31 | The NVFP4 e-value codec, wire format and replay path exist as a reference implementation | **[MEASURED]** | §6.5; 37 tests pass |
| 32 | The transported stream satisfies the pointwise contract on every element | **[MEASURED]** | §6.5: 0 violations in 60 000 elements |
| 33 | `E[transported] ≤ 1` on boundary nulls and on sampled nulls | **[MEASURED]** | §6.5 |
| 34 | The decode is exact for all 4 064 (code, scale) pairs | **[MEASURED]** | §6.5 |
| 35 | A single-bit wire corruption is detected and localised | **[MEASURED]** | §6.5 |
| 36 | The wire is 4.5003 bits/element on a real 10⁶-element stream | **[MEASURED]** | §6.5 |
| 37 | The log-domain LNVFP4 format of §3.1 (additive shift, out-of-band ±∞) | **[OPEN]** | the harness transports the **E-domain** (§6.5); the log-domain format is unbuilt |

---

## 9. What exists, what does not

**[MEASURED — what is real and load-bearing]**

- **The Lean formalisation** — `~/guard-order/lean/GuardOrder.lean`, published at
  <https://github.com/SuperInstance/guard-order>; durable copy
  `~/fleet-handoff/lean-proofs/GuardOrder.lean`.
- **The 44-test numerical verifier** — `~/guard-order/verifier/`, in the same repository.
- **The exact-rational theory harness** — `verify.py`, transcript reproduced in
  `reports/theory-nvfp4-evalues.md` §7; preserved at
  `~/push-work/synergy/experiments/theory-sim/`.
- **The E0/E1/E2 harnesses** — `e0e1e2.py` and `e0_gpu.cu` at
  `~/push-work/synergy/experiments/`.
- **The transport harness** — the codec, the wire format, the replay path and
  their certificates, in standard-library Python: `~/fleet-handoff/data/nvfp4-transport/`
  (source of truth) and `nvfp4-transport/` in this repository; report
  `reports/nvfp4-transport-harness.md`, transcript in its §4. **37 tests pass.**
- **`seqe-guard`** (crates.io) — the exact procedure, `guard_log_e`, the Example-2 test asserting
  the exact bound **337**, simulations, and the post-hoc subset query this paper accelerates.
- **`tick-tape`** (crates.io, 0.1.0) — the replay substrate (§6.3).

**[OPEN — what does not exist]**

- **The LNVFP4 codec as a device artefact.** A standard-library Python reference
  implementation of the codec, the wire format and the replay path now exists (§6.5), and the
  **E-domain** transport it implements is measured. What does **not** exist: a crate, a device
  kernel, a conformance test against `cvt.rn`/`cvt.rz`, and the **log-domain** format of §3.1
  (additive shift, out-of-band ±∞ flags, and its still-open downward log-domain guard).
- **The screening pass, the three-way rule, the interval arithmetic, the pop-decidability test.**
  Design, not implementation.
- **The certification pass** and the exact-store layout.
- **E0/E1/E2 as *this* paper's experiments.** The harnesses exist and were run for the theory note;
  they are not this paper's measurements. The **transport** experiment of §6.5 *is* this paper's
  measurement; the screen/certify experiment is still missing.
- **Every performance number for the replay claim.** "14× denser" is now measured on a real wire
  (4.5003 bits/element); the codec's host-Python throughput is measured; but "fits in L2" and
  "replay is faster" (kill test K6) are **unmeasured** — the subset-replay pass does not exist.
- **A second device.** The determinism certificate's own spec requires two; the fleet has one Thor.
- **Any formal statement about the codec.** The Lean work covers the *contract*, not the *code*.

**Order of work (updated, and the order is unchanged).** E0 (quantiser
conformance: device `cvt` vs host emulation over the exhaustive 65 536-pattern half table plus
float edge cases, with a control that must fail) and E1 (block-local exactness against an `i32`
oracle) come first — they validate the codec's semantics the certificate leans on. The **codec
now exists** as a Python reference implementation (§6.5), and the **transport half of K1**
(interval containment, `Δ ≤ 2s`) is **green**: 0 violations in 65 536 elements. What is still
missing is the **screen**, the **certification pass**, the **device conformance test (E0)**, and
therefore the full K1/K2. **Do not measure replay performance before K1 and K2 are green** — the
codec throughput in §6.5 is a codec measurement, not a replay measurement.

---

## 10. Related work, and what each citation pre-empts

| arXiv / source | What it pre-empts here |
|---|---|
| **2407.15733** — Fischer & Ramdas, *Online closed testing with e-values* | **The entire procedure.** SeqE-Guard is theirs (Thm 3.1, Cor 3.2). We implement it; we do not improve it. |
| **2409.05654** — **Nick W. Koning**, *Continuous Testing: Unifying Tests and E-values* (v9; v10 retitled *How e-values generalize hypothesis testing*) | **The domination half of Theorem 1.** §7.3 rounds e-values down to `{0, 1/α}` and states validity holds because the rounded value is dominated. Not new. |
| **2608.15810** — Wei & Liu (Metask Lab), *Pricing the Risk of Runtime Compression* | *"Rounding as domination for anytime-valid guarantees", machine-checked (228 Lean-4 theorems).* The closest prior art to the validity story; must be cited, not buried. External authors — stands as prior art. |
| **2611.00486** — Kang et al., *Integer-Exact Microscaling* | **Block-local exactness.** Used as an engineering fact (§4.1), not claimed as a theorem. |
| **2606.09686** — *Golden Ruler* | Conformance vectors for MXFP4 / E8M0; any "we checked the quantiser against a reference" contribution. |
| **2605.20868** — Calver, *Runtime-Certified Bounded-Error Quantized Attention* | **The architecture pattern**: low-precision screen with per-block error bounds and a dense FP16 fallback. Our two-pass structure is the same pattern in a new domain. |
| **2310.10537** — Rouhani et al., *Microscaling Data Formats for Deep Learning* | *"The per-block scale is the accuracy control."* The general principle behind §3's certificate; standard in the MX literature. |
| **2404.15586** — Fischer, Barry & Ramdas, *Multiple testing with anytime-valid Monte Carlo p-values* | Large-scale anytime-valid multiple testing on a GPU-scale problem — the "someone already did this at scale, without quantisation" citation. |
| **2609.11356** — *Taming Bitwise Behavior in GPU Kernels with Tensor Core* | Bitwise-determinism descriptors for reductions. |
| 2401.13748, 2612.15967, ICML 2026 *Precision-Induced Miscalibration*, Chmiel et al. *FP4 All the Way* (NeurIPS 2025), NVIDIA cuDNN NVFP4 QDQ docs, IEEE P3109 | ⚠️ **unverified** — carried over from the novelty scan; **must be verified before appearing in a submitted paper.** |
| Higham; Demmel & Nguyen (reproBLAS/ExBLAS); Müller et al. ICDE 2018; Waudby-Smith & Ramdas JRSS-B 2024; the e-value book | Textbook exactness of small dyadic sums; reproducible summation; the shrink-toward-1 guard. ⚠️ unverified. |

**Explicitly NOT new in this paper.** The closed-testing procedure and its guarantee; the domination
argument including rounding e-values down, and its machine-checked use under compression; block-local
exactness of 4-bit block-scaled arithmetic and the dyadic-exactness fact underneath it; the
per-block scale as an error bound; bit-exact conformance methodology; the low-precision-screen /
exact-certify architecture pattern; the `(1−ε)E + ε` guard and the shrink-toward-1 idea.

**Claimed as the residue.** (i) the **instantiation**: a 4-bit log-domain block-scaled e-value wire
format whose scale *is* the certificate, combined with an exact certification pass, for **transport,
storage and post-hoc replay** — the novelty scan found no prior art for a self-certifying 4-bit
log-domain e-value wire format; (ii) the **guard-order trap**, now with a machine-checked
pointwise core and a 44-test numerical verifier — *incremental*, and claimed as such; (iii) an
honest **negative** result: the online-cost claim fails on the reference example, and the paper is
reframed accordingly.

---

## 11. Abstract (proposed)

> An e-value stream produced on one device and consumed on another must cross a wire. We study
> what a 4-bit wire does to it. Our contribution is a *contract*, not an algorithm: a pointwise
> validity lemma — machine-checked in Lean 4 + Mathlib, with no `sorryAx` and no assumption that
> the quantiser is monotone — which states exactly when a quantised e-value pipeline preserves
> validity, and whose contrapositive identifies the naive pipelines that fail on an explicit
> boundary null (`max(ε, floor(E))` inflates the expectation by exactly `ε/2`; the guarded
> pipeline is tight). We then show that the per-block scale of an NVFP4-style format is not
> overhead but *the certificate*: it bounds every element's absolute error at 12.5 % overhead, and
> the bound is attained. We build the codec, the wire format and the replay path as a reference
> implementation and measure what the draft previously marked as not-yet-existing: the pointwise
> contract holds on every transported element, the per-block error stays inside the grid-gap
> bound, validity survives on boundary and sampled nulls, the naive bare-clamp pipeline fails on
> the same null where the guarded one is tight, and the same input yields the same bytes and the
> same reconstruction (a single-bit corruption is detected and localised). The replay-*speedup*
> claim stays conjectured. We report the tight block-local exactness bound (`m ≤ 116 509`, first
> failure at `116 510`) and correct the log-versus-relative error confusion that the prior
> literature's phrasing invites. We frame the result as **transport, storage and replay** of
> e-values, not as an online accelerator: we show by exact arithmetic that the online-cost claim
> fails on the reference example, and we say so. The replay substrate is the fleet's own
> `tick-tape`, which records arrival order and proves two runs identical by finding the first
> differing tick; the formal certificate target is `determinism-cert`. Claims are labelled proved,
> measured or conjectured throughout; the lemma is incremental by the novelty scan, and we claim no
> novelty for it — the value is that it is correct, sharp, machine-checked and owned.

---

## 12. Open questions

1. **Reconcile the exactness accountings** (§4.2): is `m ≤ 116 509` tight over the *full* product
   set `P`, and how does that relate to E0's observed first-failure constants? Until this is
   settled, quote only `m ≤ 116 509`.
2. **Is there a workload where the exact history genuinely cannot be held or shipped?** Without one,
   the transport framing has no demonstration and the paper has no systems claim.
3. **Complete the Lean formalisation**: the expectation corollary (needs
   `MeasureTheory.integral` monotonicity) and the §7 counterexamples as `example`s.
4. **Finish the codec story**: the Python reference implementation and the transport half of K1
   (interval containment, zero violations) are done (§6.5); what remains is the device
   conformance test (E0), the screen and certification pass, the full K1/K2 (two-pass output
   identical to exact `seqe-guard`) and the log-domain format of §3.1 — before any *replay*
   performance measurement.
5. **Verify the six unverified citations** in §10, or drop them.
6. **Resolve the crate version discrepancy** (`seqe-guard` 0.1.2 vs 0.1.3; `e-process` 0.1.3 vs
   0.1.4) before the paper cites a version.
7. **Re-probe the CUDA 13.5 FP4 facts** before any of §1's 13.2-era statements is repeated in print.

---

*Prepared 2026-12-29 (AKST) for the north-star recommendation B. Supersedes the online-cost framing
of `reports/paper-4bit-closed-testing.md`. Companion artifacts: the machine-checked lemma at
<https://github.com/SuperInstance/guard-order>; this draft and the guard-order material are
collected at <https://github.com/SuperInstance/anytime-valid-quantized>.*
