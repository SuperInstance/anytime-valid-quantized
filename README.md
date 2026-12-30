# anytime-valid-quantized

**Anytime-valid e-values over a 4-bit wire: certified, bounded-error transport, storage and replay.**

This repository collects the revised draft of the 4-bit e-value paper and the machine-checked
validity lemma it rests on.

## Thesis

> E-values survive NVFP4 transport with bounded, certified error; sequential tests remain
> anytime-valid across a 4-bit wire — and the certificate travels with the data, because the
> per-block scale *is* the error bound.

The paper is about **transport, storage and replay** of e-values, **not** about online cost. An
earlier draft led with an online-cost claim; that claim fails on its own reference example
(exact arithmetic: a crossing event occurs at essentially every step in the flagship regime), so
it is withdrawn and stated plainly in the draft rather than repeated.

## Contents

| Path | What it is | Status |
|---|---|---|
| `paper-4bit-transport-reframe.md` | the revised draft | every claim labelled **proved** / **measured** / **conjectured** |
| `guard-order/lean/GuardOrder.lean` | the pointwise core of the guard-order theorem, in Lean 4 + Mathlib | **machine-checked** (exit 0; axioms `[propext, Classical.choice, Quot.sound]`; no `sorryAx`) |
| `guard-order/verifier/` | standard-library Python verifier for the same contract on the E2M1 grid | **44 tests pass** |
| `guard-order/guard-order-lean.md` | the record: what was formalized, real elaboration output, what it does and does not establish | reference |
| `nvfp4-transport/` | the **transport / storage / replay harness**: the guarded NVFP4 codec, the 4.5-bit wire format, the replay path and the certification harness (`certify.py`), with its transcript in `results/` | **37 tests pass**; measurements in `nvfp4-transport-harness.md` |
| `nvfp4-transport-harness.md` | the report for the harness: real numbers (error distribution, validity on nulls, replay determinism, exactness regime), the draft-tag changes it forces, and its limitations | reference |

The upstream repository for the lemma is <https://github.com/SuperInstance/guard-order>; this
repository republishes it alongside the draft for convenience.

## The contract (informal)

For `x ≥ 0`, `ε ∈ (0,1)`, clamp `c ∈ [0,ε]`, a downward quantiser `Q` (`Q y ≤ y`) and a
downward-computed guard `G` (`G z ≤ (1−ε)z + ε`):

```
0 ≤ max(c, Q(G x)) ≤ (1−ε)x + ε
```

The only upward step is the clamp, and it is safe exactly when `c ≤ ε` (the affine guard's range
is `[ε,∞)`). Taking expectations gives `E[H] ≤ (1−ε)E[E] + ε ≤ 1`, so `H` is an e-value.

**No monotonicity of the quantiser is assumed** — so a data-dependent per-block scale, a dithered
code path, or a table-driven codec is all covered.

## Reproduce

```bash
# Python verifier (no dependencies beyond the standard library + pytest)
cd guard-order/verifier && python3 -m pytest -q test_guard_order.py

# the transport / storage / replay harness (standard library only)
cd nvfp4-transport && python3 -m pytest -q && python3 certify.py

# Lean (needs elan, Lean 4.34.1, Mathlib at the pinned rev)
cd guard-order/lean && lake env lean GuardOrder.lean
```

## Novelty — stated honestly

The novelty scan rates the guard-order lemma **INCREMENTAL** and block-local exactness **KNOWN**.
This repository claims **no** new theorem:

- the closed-testing procedure and its guarantee are Fischer & Ramdas (arXiv:2407.15733);
- the domination argument, including rounding e-values down, is Koning (arXiv:2409.05654 §7.3),
  and its machine-checked use under compression is Wei & Liu (arXiv:2608.15810);
- block-local exactness of 4-bit block-scaled arithmetic is Kang et al. (arXiv:2611.00486) plus
  textbook dyadic-sum exactness;
- the per-block scale as an error bound is standard in the MX literature (arXiv:2310.10537).

What this repository does claim is that the validity lemma is now **correct, sharp,
machine-checked, and owned** — a lemma a systems paper can cite — and that the surrounding
transport/storage/replay construction is honestly scoped, including a **negative** result: the
online-cost claim fails on the reference example.

## What is *not* here

The **codec exists now**, as a standard-library Python reference implementation under
`nvfp4-transport/` (the E-domain wire format of §6.5 of the draft: 4.5 bits/element, a
power-of-two global scale, an E4M3 per-block scale that doubles as the error certificate, and a
replay path that reconstructs the transported values bit-exactly). What **does not** exist: a
crate, a device kernel, the log-domain LNVFP4 format of §3.1, the screening pass, the
certification pass, the Fischer–Ramdas subset-replay pass, a second device, and every
**replay-performance** measurement — the replay-speedup claim stays conjectured. The draft says
so, in a table, with the order of work. Nothing in this repository should be read as a claim
that a 4-bit e-value *testing* pipeline has been built.

MIT.
