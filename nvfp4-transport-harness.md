# The NVFP4 e-value transport harness: TRANSPORT / STORAGE / REPLAY, certified

**Date:** 2026-12-29 (AKST) · **Box:** NVIDIA Jetson Thor (aarch64, compute capability 11.0) · **Python:** 3.12.3
**Lane:** north-star recommendation B — advancing `reports/paper-4bit-transport-reframe.md` from conjecture to measurement.

**What this is.** The paper draft's transport section (§6) said the codec, the
replay mechanism and the certificates *do not exist yet*. They now exist, in
standard-library Python, at
**`~/fleet-handoff/data/nvfp4-transport/`** (source of truth; the same tree is
published in `SuperInstance/anytime-valid-quantized` under `nvfp4-transport/`).

**What it is not.** It is not the Fischer–Ramdas subset-replay pass, not a
device kernel, and not a two-device comparison. Every claim below is tagged
**[MEASURED]** (produced by the run whose transcript is reproduced verbatim) or
**[ARITH]** (exact rational arithmetic, checkable by hand).

---

## 0. The claim being advanced

The draft's §6.4 table says the wire is "validity-preserving end-to-end …
**[PROVED]** conditional on Lemma A + §3.2, which are **[PROVED]**; the
*implementation* is unbuilt", and that "post-hoc subset replay over a
transported history is bit-identical to exact replay" is
"**[PROVED]** as an argument; **[OPEN]** as an implementation".

This note closes the *implementation* half for the codec layer, with numbers,
and leaves the rest of the draft's open list exactly where it was.

---

## 1. The pipeline

The transport is the guard-order order of the machine-checked lemma
(theory note, Theorem 1 / Corollary 1(a)):

```
H = max( c , q_down_s( affine_guard_down(E) ) )        with   0 <= c <= eps
```

* `affine_guard_down(x)` computes `(1-eps)*x + eps` **in exact rationals** and
  then rounds **down** to binary64.  The theory note (§3.3, §4.2) shows that an
  RNE-computed guard can exceed the exact guard by one ulp and thereby break the
  pointwise contract; this implementation cannot.
* `q_down_s` is the **E2M1 floor** onto the grid `s*G` with
  `G = {0, 1/2, 1, 3/2, 2, 3, 4, 6}`.  Every comparison is exact
  (`fractions.Fraction`), so the floor never rounds up.
* `s = s_block * 2^e`: `s_block` is an **E4M3** byte (floor of the block amax
  divided by `6*2^e`), `2^e` is a **power-of-two** per-tensor global scale.
  The power of two is not cosmetic — with a general binary32 global scale the
  decode rounds upward and validity breaks (theory note §3.3/§7.3).
* The clamp is applied **last**, at `c <= eps`, and `c` is carried in the wire
  header, so the clamp is part of the format, not of the decoder's discretion.

**Wire format** (little endian, deterministic):

```
header : "LNV4EVAL" | u16 version | u16 flags | u16 block_size
       | u32 n_blocks | u32 n_elements | f64 eps | f64 c | i32 s_global_exp
block  : u8 s_block (E4M3 code) | 8 bytes of packed 4-bit E2M1 codes
```

**Cost: 4 bits per element + 8 bits per 16 elements = 4.5 bits/element.**

**Scope — the E-domain, not the draft's log-domain format.**  This harness transports
e-values in the **E-domain** with a *multiplicative* per-block scale, because the
guard-order contract is a statement about `E` (the draft's §2.7 design rule: the
contract is stated on the reconstructed value `E = exp(ℓ)`).  It is **not** the
log-domain LNVFP4 format of the draft's §3.1 — the two-level additive shift, the
out-of-band ±∞ flags and the still-open downward log-domain guard (§2.7) remain
unimplemented.  The E-domain variant is the one for which the machine-checked
lemma applies verbatim, and it is what is certified here.

---

## 2. What was measured

The transcript is reproduced verbatim in §4; the numbers below are taken from it.
Seed 20261229, deterministic.

### 2.1 The pointwise contract **[MEASURED]**

`H <= (1-eps)*E + eps` on **every** transported element, for
`eps in {0.05, 0.25, 0.5}`, 20 000 elements each: **0 violations**, worst
excess `0`.  The implemented guard never exceeds the exact affine guard
(0 violations over 6 000 checks).

This is the *premise* of the machine-checked lemma, verified on the
implementation rather than only on paper.  The sequential (conditional)
e-value property then follows from Theorem 2 of the theory note — the harness
verifies the premise, not the filtration.

### 2.2 The per-block error certificate **[MEASURED]**

65 536 elements, 4 096 blocks, `eps = 1/4`:

| quantity | value |
|---|---|
| `|guarded - decoded|` mean | `0.159441` |
| `|guarded - decoded|` max | `0.562334` |
| `error / s` mean | `0.604050` |
| `error / s` p50 | `0.461735` |
| `error / s` p90 | `1.432339` |
| `error / s` p99 | `1.943596` |
| `error / s` max | `1.999869` |
| elements with `error/s > 2` | **0** |
| elements with `error/s > 1` | **11 371** of 65 536 |

**This is a correction to the draft, and it is stated plainly.** The draft's
§3.3 says "the **absolute** error of any E2M1 quantiser on that block is
bounded by `s`".  That is the **round-to-nearest** bound (half the worst grid
gap `2s`).  The only validity-safe quantiser is the **floor**, and the floor
lands in `[grid, grid + gap)` with the E2M1 gap reaching `2s` (between the
codes `4` and `6`).  The measured worst ratio is `1.999869 < 2`, and
**11 371 of 65 536 elements exceed `1*s`**.  The correct certificate for this
pipeline is therefore the **interval containment** of the draft's own Lemma A,
`ẽ_i ∈ [ẽ_i, ẽ_i + Δ_i]` with `Δ_i <= 2*s`, and not the scalar bound `s`.
The draft's `s` bound should be quoted only for RNE — which §7.5 shows is a
validity hazard and is not used here.

### 2.3 Validity preservation **[MEASURED]**

`E[transported] <= 1` under every null measured (expectations computed as
exact rationals):

| null | `E[E]` | `E[transported]` | valid? |
|---|---|---|---|
| `E in {0,2}`, `P = 1/2` (boundary, `E[E]=1` exactly) | `0.9965000000` | `0.9662343750` | yes |
| `E ~ Exp(1)` (mean 1) | `0.9973189884` | `0.8501746094` | yes |
| `E ~ U(0,2)` (mean 1) | `1.0028503685` | `0.8432234375` | yes |

Two-point boundary nulls `E in {0,x}`, `P(E=x) = 1/x` (`E[E] = 1` exactly):

| x | `E[transported]` | valid? |
|---|---|---|
| `0.5` | `0.9687500000` | yes |
| `1.0` | `0.9375000000` | yes |
| `2.0` | `0.9687500000` | yes |
| `3.0` | `0.9791666667` | yes |
| `1.75` | `0.9642857143` | yes |
| `2.75` | `0.9772727273` | yes |
| `3.75` | `0.9833333333` | yes |

Note the `E[E]` column: the *sampled* nulls have mean slightly off 1
(`1.0028503685` for `U(0,2)`) because they are finite samples; the validity
statement is about the population mean, and the pointwise contract (which is
the actual proof obligation) is exact everywhere.

### 2.4 The bare-clamp counterexample **[ARITH]** + **[MEASURED]**

On the boundary null `E in {0,2}`, `P(E=2) = 1/2` (`E[E] = 1` exactly), with
the identity floor (both atoms are E2M1 grid points):

| `eps` | naive `max(eps, q_down(E))` | guarded `max(eps, q_down((1-eps)E+eps))` |
|---|---|---|
| `0.05` | `1.0250000000` **invalid** | `0.9625000000` valid |
| `0.25` | `1.1250000000` **invalid** | `0.9687500000` valid |
| `0.50` | `1.2500000000` **invalid** | `1.0000000000` valid (tight) |

`E[f] = 1 + eps/2` exactly for the naive pipeline — reproduced from the
harness, not asserted.

### 2.5 Replay determinism **[MEASURED]**

200 rounds of 512 elements each:

* identical wire bytes: **200/200**
* identical SHA-256 of the wire: **200/200**
* `replay(bytes) == transport(input)`, element for element, codes and scales
  included: **200/200**

**Negative control:** flipping one code bit in the wire is detected and
localised by `compare_wires`, which reports the first differing element index
(`0` in the measured case).  This is the `tick-tape` "first differing tick"
comparison applied to a transported e-value stream.

**What this does not establish:** two-device agreement.  The fleet has one
Thor; `determinism-cert`'s own spec requires two devices.  That part of the
draft's Conjecture 6 stays open.

### 2.6 The exactness regime `m <= 116509` **[ARITH]** + **[MEASURED]**

The Proposition-4 arithmetic, executed as code:

```
144*116509 = 16777296   smallest odd reduction available = 135   2^24 = 16777216
even case impossible (144*m < 2*(2^24+1)) : True
odd case impossible (reduction budget 79 < 135) : True
largest odd 4S reachable = 16777161  <  2^24 : True
```

Measurements:

* 20 000 random 16-element blocks, two summation orders each:
  **f32 != exact: 0**, **order disagreements: 0**, max `|4S| = 3252`
  (against `2^24 = 16 777 216`).
* `m = 116 509`: `4S = 16 777 073` (odd part `< 2^24`), binary32 accumulation
  **exact**, error `0`.
* `m = 116 510`: `4S = 16 777 217 = 2^24 + 1`, binary32 returns `4 194 304`
  instead of `16 777 217/4`, error **`-1/4`** — the first failure, reproduced.

### 2.7 Decode exactness **[MEASURED]**

All **4 064** (E2M1 code, E4M3 scale) pairs decode **exactly**: `0` inexact in
binary64 and `0` inexact in binary32.  With a power-of-two global scale the
multiplication by `2^e` is exact as well, so the replayed value *is* the
transported value — the transport is lossless in the sense that matters for
replay: the reconstruction is bit-identical to what the transmitter computed.

### 2.8 What goes on the wire **[MEASURED]**

1 000 000 elements: **562 542 bytes = 4.5003 bits/element** (binary64 would be
`64` bits/element, `14.2x` more).  SHA-256 of that wire:
`00bfc3d56643f9f0edc17e89b6234e82c646a89800bb8427ef243e1e5de729a9`.

### 2.9 Codec throughput **[MEASURED] — and deliberately scoped**

200 000 elements, host Python, this harness only:

```
transport 4.166 s (48008 elements/s) | serialize 0.014 s | replay 0.651 s
```

The transport is slow because every quantisation decision is exact rational
arithmetic; that is a deliberate choice (the validity argument must survive
the implementation, not just the mathematics) and this number is **not** a
device claim.  It also says **nothing** about the draft's kill test K6
("replay is faster than binary64 replay"): the Fischer–Ramdas subset-replay
pass is not implemented here, so the draft's Conjecture 7 is untouched.

---

## 3. What the draft's tags should now say

| Draft item | Before | After |
|---|---|---|
| §6.4 "the wire is validity-preserving end-to-end … the *implementation* is unbuilt" | PROVED-conditional / OPEN | **[MEASURED]** for this implementation (contract exact on every element; `E[transported] <= 1` on every null measured) |
| §6.3 Conjecture 6 (replay determinism) | **[CONJECTURED]** | **[MEASURED]** for single-device byte-level determinism (200/200); the two-device part stays **[OPEN]** |
| §9 "The LNVFP4 codec — no code, no spec, no crate" | OPEN | **[MEASURED]**: the codec, the wire format and the replay exist (Python reference implementation); still no crate, no device kernel |
| §3.3 "the **absolute** error … is bounded by `s`" | **[MEASURED]** | **[MEASURED]** but **corrected**: the floor's bound is the grid gap `2s` (measured worst ratio `1.999869`); `s` is the RNE bound |
| §7.1 "the naive pipeline fails; the guarded pipeline passes" | **[MEASURED]** (theory note) | **[MEASURED]** again, from the implementation (identical numbers: `5/4` vs `1`) |
| §4.1 exactness `m <= 116 509` | PROVED + MEASURED | unchanged, re-measured independently (`0/20 000` mismatches, first failure at `116 510`, error `-1/4`) |
| §6.4 "4-bit representation is 14x denser than binary64" | **[ARITH]** | **[MEASURED]** (4.5003 bits/element on a real wire; 14.2x vs binary64) |
| Conjecture 7 (replay speedup), §9 "a second device", the screen/certify pass, the K1/K2 kill tests | OPEN/CONJECTURED | **unchanged** |

---

## 4. The transcript, verbatim

```
==============================================================================
NVFP4 E-VALUE TRANSPORT -- CERTIFICATION TRANSCRIPT
==============================================================================
  harness : /home/caseydigennaro/fleet-handoff/data/nvfp4-transport/certify.py
  python  : 3.12.3
  seed    : 20261229
  numpy   : not required (standard library only)

==============================================================================
A. THE POINTWISE CONTRACT  H <= (1-eps)*E + eps
==============================================================================
  eps=0.05  elements=20000  violations=0  worst excess=0
  eps=0.25  elements=20000  violations=0  worst excess=0
  eps=0.50  elements=20000  violations=0  worst excess=0
  guard computed with directed (downward) rounding: violations = 0

==============================================================================
B. THE PER-BLOCK ABSOLUTE ERROR CERTIFICATE
==============================================================================
  blocks=4096  elements=65536
  |guarded - decoded| : mean=0.159441  max=0.562334
  error / block scale : mean=0.604050  p50=0.461735  p90=1.432339  p99=1.943596  max=1.999869
  elements with error/scale > 2 (grid gap bound) : 0
  elements with error/scale > 1 (the RNE bound)   : 11371

==============================================================================
C. VALIDITY PRESERVATION  E[transported] <= 1
==============================================================================
  boundary_two_point E[E]=0.9965000000  E[transported]=0.9662343750  valid=True
  exp_mean1          E[E]=0.9973189884  E[transported]=0.8501746094  valid=True
  uniform_0_2        E[E]=1.0028503685  E[transported]=0.8432234375  valid=True
  two-point boundary null family  E in {0,x}, P(E=x)=1/x  (E[E]=1 exactly):
    x=0.5    E[transported]=0.9687500000  valid=True
    x=1.0    E[transported]=0.9375000000  valid=True
    x=2.0    E[transported]=0.9687500000  valid=True
    x=3.0    E[transported]=0.9791666667  valid=True
    x=1.75   E[transported]=0.9642857143  valid=True
    x=2.75   E[transported]=0.9772727273  valid=True
    x=3.75   E[transported]=0.9833333333  valid=True

==============================================================================
D. THE BARE-CLAMP COUNTEREXAMPLE  max(eps, floor(E))
==============================================================================
  naive   max(eps, q_down(E))      E[.] = 5/4   valid=False
  eps=0.05  naive E[.]=1.0250000000 (invalid)   guarded E[.]=0.9625000000 (valid=True)
  eps=0.25  naive E[.]=1.1250000000 (invalid)   guarded E[.]=0.9687500000 (valid=True)
  eps=0.50  naive E[.]=1.2500000000 (invalid)   guarded E[.]=1.0000000000 (valid=True)

==============================================================================
E. REPLAY DETERMINISM
==============================================================================
  200 rounds, 512 elements each: identical bytes 200/200, identical SHA-256 200/200, replay == transport 200/200
  negative control: one flipped code bit -> compare_wires reports first differing element = 0

==============================================================================
F. THE EXACTNESS REGIME  m <= 116509
==============================================================================
  144*116509 = 16777296   smallest odd reduction available = 135   2^24 = 16777216
  even case impossible (144*m < 2*(2^24+1)) : True
  odd case impossible (reduction budget 79 < 135) : True
  largest odd 4S reachable = 16777161  <  2^24 : True
  20000 random 16-element blocks, 2 summation orders each: f32 != exact 0, order disagreements 0, max|4S| = 3252
  m=116509 : 4S = 16777073  odd part 16777073  f32 = 4194268.25  exact? True  f32 error 0
  m=116510 : 4S = 16777217  odd part 16777217  f32 = 4194304.0  exact? False  f32 error -1/4

==============================================================================
G. WHAT GOES ON THE WIRE
==============================================================================
  elements           : 1000000
  wire bytes         : 562542
  bits per element   : 4.5003
  binary64 would be  : 64.0000 bits/element (14.2x more)
  SHA-256 of wire    : 00bfc3d56643f9f0edc17e89b6234e82c646a89800bb8427ef243e1e5de729a9

==============================================================================
H. DECODE EXACTNESS  code * s_block * 2^e
==============================================================================
  4064 (E2M1 code, E4M3 scale) pairs: inexact in binary64 0, inexact in binary32 0

==============================================================================
I. CODEC THROUGHPUT  (host Python, this harness only)
==============================================================================
  200000 elements: transport 4.166 s (48008 elements/s), serialize 0.014 s, replay 0.651 s
  wire 112542 bytes = 4.5017 bits/element = 7.98 MB/s of payload written
```

The full transcript (including the summary of tagged results) is at
`~/fleet-handoff/data/nvfp4-transport/results/certify-output.txt`, and the
machine-readable form at `results/certify-results.json`.

---

## 5. The tests

```
$ cd ~/fleet-handoff/data/nvfp4-transport && python3 -m pytest -q
.....................................                                    [100%]
37 passed in 1.33s
```

The suite covers: the contract (`H <= (1-eps)E + eps`) on samples and the
downward guard; the bare-clamp counterexample (`E[f] = 1 + eps/2 > 1`) and the
guarded pipeline passing the same null; replay determinism (identical bytes,
identical SHA-256, replay == transport, single-bit corruption detected and
localised, corrupt wire rejected, short last block round-tripped); the error
bound (`0 <= guarded - decoded <= 2*s` per block, floor never above the input);
validity (`E[transported] <= 1`) on three sampled nulls and seven boundary
nulls; the codec unit facts (E2M1 grid and code round-trip, `-0.0` as a
distinct code, E4M3 floor, 254 finite E4M3 codes, the sign bit); and the
exactness regime (the `m <= 116509` arithmetic, exactness at `116509`,
failure with error `-1/4` at `116510`, and exact decoding of all 4 064
(code, scale) pairs).

---

## 6. Limitations, stated plainly

1. **One device.** No cross-device comparison was run; the fleet has one Thor.
2. **Marginal, not conditional, validity.** The harness measures the pointwise
   contract and the marginal expectation.  The sequential e-value property is
   the theory note's Theorem 2 given the pointwise contract; the harness checks
   the premise, not a filtration.
3. **No subset-replay pass.** Conjecture 7 (replay speedup) and kill test K6
   remain open.  The throughput number in §2.9 is a codec measurement.
4. **The screen/certify split of §6.2 is still unbuilt.** This harness is the
   transport half only.
5. **The error certificate is the grid gap `2s`, not `s`** — see §2.2.  The
   draft has been corrected accordingly.
6. **No device kernel, no conformance test against `cvt.rn`/`cvt.rz`**, no
   crate, no PyPI release (the name is quota-reserved and unpublished).
7. The scale-selection rule used here (floor the block amax divided by
   `6*2^e`, with an anti-degeneracy floor at the smallest positive E4M3 value)
   is one choice among several; the validity argument is scale-independent,
   but the *loss* numbers in §2.2 are specific to it.
8. **The E-domain, not the log-domain format.**  The wire here carries `E`
   values with a multiplicative block scale, because the guard-order contract
   is a statement about `E`.  The draft's log-domain LNVFP4 format (§3.1: the
   two-level additive shift, the out-of-band ±∞ flags) is **not** implemented,
   and neither is a provably downward log-domain guard (draft §2.7, still
   **[OPEN]**).

## 7. Provenance

* Theory: `reports/theory-nvfp4-evalues.md` (guard-order lemma, E2M1/E4M3
  grids, the one-ulp guard counterexample, Proposition 4).
* Machine-checked core: `~/guard-order` (Lean 4 + Mathlib) and
  `~/fleet-handoff/lean-proofs/GuardOrder.lean`.
* Paper draft: `reports/paper-4bit-transport-reframe.md`.
* Harness: `~/fleet-handoff/data/nvfp4-transport/`
  (`nvfp4_transport.py`, `exactness.py`, `certify.py`,
  `test_nvfp4_transport.py`).
* Published: `SuperInstance/anytime-valid-quantized` (`nvfp4-transport/`).