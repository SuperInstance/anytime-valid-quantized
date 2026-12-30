# nvfp4-transport — an NVFP4 e-value transport harness

Standard-library Python (no numpy required).  Source of truth for the
"4 bits on the wire" transport / storage / replay contribution of
`reports/paper-4bit-transport-reframe.md`.

## What it does

| Stage | What happens |
|---|---|
| **TRANSPORT** | a stream of e-values (finite, non-negative) is guarded (`G(x) = (1-eps)*x + eps`, computed in exact rationals and rounded **down** to binary64), floored onto the E2M1 grid of a per-block scale `s = s_block * 2^e` (`s_block` an E4M3 byte, `2^e` a power-of-two per-tensor global scale), then clamped at `c <= eps`. |
| **STORAGE** | the result is serialised to a deterministic little-endian wire format: `u8` E4M3 block scale + 16 packed 4-bit E2M1 codes per block of 16 elements, i.e. **4.5 bits per element**. |
| **REPLAY** | the bytes are parsed back and the transported e-values are reconstructed; the reconstruction is *bit-identical* to the transported values (the decode `code * s_block * 2^e` is exact for all 4064 (code, scale) pairs). |
| **CERTIFY** | `certify.py` measures the contract, the error certificate, validity on nulls, the bare-clamp counterexample, replay determinism, the exactness regime and the wire size, and tags every result **MEASURED** or **ARITH**. |

The pipeline is the guard-order order of the machine-checked lemma.  It transports
e-values in the **E-domain** with a *multiplicative* per-block scale — the
domain in which the guard-order contract applies verbatim.  It is **not** the
draft's log-domain LNVFP4 format (§3.1), which remains unimplemented.

```
H = max(c, q_down_s( affine_guard_down(E) ) )   <=   (1-eps)*E + eps
```

## Files

| File | What it is |
|---|---|
| `nvfp4_transport.py` | the library: E2M1/E4M3 grids, the downward guard, the floor quantiser, the transport, the wire format, replay, `compare_wires`, `wire_digest` |
| `exactness.py` | block-local binary32 exactness (Proposition 4): the `m <= 116509` arithmetic and its measurement |
| `certify.py` | the certification harness (sections A..I) |
| `test_nvfp4_transport.py` | the pytest suite |
| `results/certify-output.txt` | the transcript of the last run, verbatim |
| `results/certify-results.json` | the same results, machine-readable |

## Run it

```bash
cd ~/fleet-handoff/data/nvfp4-transport
python3 -m pytest -q            # the test suite
python3 certify.py              # the certification transcript
```

Both are deterministic (fixed seed 20261229) and use only the standard
library plus `pytest` for the tests.

## Honest scope

- The harness certifies the **pointwise** contract and the **marginal**
  expectation of the transported stream under the nulls it measures.  The
  sequential (conditional) e-value property is a *theorem* given the pointwise
  contract (theory note, Theorem 2) — the harness verifies the premise, not
  the filtration.
- The per-element absolute error of the **floor** quantiser is bounded by the
  E2M1 grid gap `2*s`, not by `s`; the `s` bound is the round-to-nearest
  bound, and RNE is a validity hazard for e-values.  See section B of the
  transcript.
- The throughput number in section I is a **host-Python codec measurement**.
  It says nothing about the replay-speedup claim (kill test K6): the
  Fischer–Ramdas subset-replay pass is not implemented here.
- No second device was involved.  Replay determinism is measured *within* one
  device (same input → identical bytes → identical reconstruction), with a
  negative control that a single flipped code bit is detected and localised.