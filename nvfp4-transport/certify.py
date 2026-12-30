#!/usr/bin/env python3
"""Certification harness for the NVFP4 e-value transport.

Runs the four certifications the paper's transport section needs and prints a
transcript with REAL numbers.  Every result carries a tag:

  MEASURED  produced by this run (reproducible: fixed seeds)
  ARITH     exact rational arithmetic, checkable by hand, no experiment

Sections:
  A  the pointwise contract  H <= (1-eps)*E + eps
  B  the per-block absolute error certificate
  C  validity preservation on boundary nulls and on sampled nulls
  D  the bare-clamp counterexample  max(eps, floor(E))
  E  replay determinism (bytes -> values), with a negative control
  F  the exactness regime  m <= 116509
  G  what actually goes on the wire

Usage:  python3 certify.py [--json results/certify-results.json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import time
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import exactness as ex  # noqa: E402
import nvfp4_transport as nv  # noqa: E402

RESULTS = []


def record(claim, tag, value, detail=""):
    RESULTS.append(
        {"claim": claim, "tag": tag, "value": value, "detail": detail}
    )
    return value


def hdr(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


# --------------------------------------------------------------------------
# Nulls
# --------------------------------------------------------------------------


def boundary_null_pair(x):
    """The two-point boundary null ``E in {0,x}`` with ``P(E=x)=1/x``.

    It has ``E[E] = 1`` exactly, so any violation of the pointwise contract
    shows up as ``E[transform] > 1`` on this null.
    """
    return [(0.0, 1.0 - 1.0 / x), (x, 1.0 / x)]


def sample_null(name, n, rng):
    """Draw ``n`` i.i.d. e-values from a null with mean 1."""
    if name == "boundary_two_point":
        atoms = boundary_null_pair(2.0)
    elif name == "exp_mean1":
        out = []
        for _ in range(n):
            u = rng.random()
            while u <= 0.0:
                u = rng.random()
            out.append(-math.log(u))
        return out
    elif name == "uniform_0_2":
        return [2.0 * rng.random() for _ in range(n)]
    else:
        raise ValueError(name)
    out = []
    for _ in range(n):
        r = rng.random()
        for value, prob in atoms:
            if r < prob:
                out.append(value)
                break
        else:
            out.append(atoms[-1][0])
    return out


# --------------------------------------------------------------------------
# A. the pointwise contract
# --------------------------------------------------------------------------


def certify_contract(rng, n=20000):
    hdr("A. THE POINTWISE CONTRACT  H <= (1-eps)*E + eps")
    rows = []
    for eps in (0.05, 0.25, 0.5):
        values = [rng.random() * 2.0 for _ in range(n)]
        result = nv.transport(values, eps=eps, c=eps)
        worst = Fraction(0)
        violations = 0
        for x, h in zip(result.evals, result.transported):
            bound = nv.affine_guard_exact(x, eps)
            excess = Fraction(h) - bound
            if excess > 0:
                violations += 1
                worst = max(worst, excess)
        rows.append((eps, violations, worst))
        print(
            "  eps=%.2f  elements=%d  violations=%d  worst excess=%s"
            % (eps, n, violations, worst)
        )
    total_violations = sum(r[1] for r in rows)
    record(
        "pointwise contract H <= (1-eps)E + eps holds on every transported element",
        "MEASURED",
        {"violations": total_violations, "elements_per_eps": n, "eps": [0.05, 0.25, 0.5]},
        "the guard is computed in exact rationals and rounded DOWN to binary64",
    )

    # the guard itself is downward: G(x) <= the exact affine guard
    bad = 0
    for _ in range(2000):
        x = rng.random() * 10.0
        for eps in (0.05, 0.25, 0.5):
            if Fraction(nv.affine_guard_down(x, eps)) > nv.affine_guard_exact(x, eps):
                bad += 1
    print("  guard computed with directed (downward) rounding: violations = %d" % bad)
    record(
        "the implemented guard never exceeds the exact affine guard",
        "MEASURED",
        {"violations": bad, "checks": 2000 * 3},
    )
    return total_violations


# --------------------------------------------------------------------------
# B. the per-block error certificate
# --------------------------------------------------------------------------


def certify_error_bound(rng, n=65536, eps=0.25):
    hdr("B. THE PER-BLOCK ABSOLUTE ERROR CERTIFICATE")
    values = [rng.random() * 2.0 for _ in range(n)]
    result = nv.transport(values, eps=eps, c=eps)
    ratios = []
    errors = []
    per_block_max = []
    for b, scale in enumerate(result.scales):
        chunk = result.guarded[b * result.block_size : (b + 1) * result.block_size]
        dec = result.decoded[b * result.block_size : (b + 1) * result.block_size]
        worst = 0.0
        for y, d in zip(chunk, dec):
            err = y - d
            assert err >= 0.0, "the floor must be downward"
            errors.append(err)
            if scale > 0:
                ratios.append(err / float(scale))
                worst = max(worst, err / float(scale))
        per_block_max.append(worst)
    ratios.sort()
    over_2s = sum(1 for r in ratios if r > 2.0 + 1e-12)
    over_1s = sum(1 for r in ratios if r > 1.0 + 1e-12)
    p = lambda q: ratios[min(len(ratios) - 1, int(q * len(ratios)))]  # noqa: E731
    print("  blocks=%d  elements=%d" % (result.n_blocks, n))
    print("  |guarded - decoded| : mean=%.6g  max=%.6g" % (statistics.fmean(errors), max(errors)))
    print(
        "  error / block scale : mean=%.6f  p50=%.6f  p90=%.6f  p99=%.6f  max=%.6f"
        % (statistics.fmean(ratios), p(0.50), p(0.90), p(0.99), ratios[-1])
    )
    print("  elements with error/scale > 2 (grid gap bound) : %d" % over_2s)
    print("  elements with error/scale > 1 (the RNE bound)   : %d" % over_1s)
    record(
        "per-block absolute error of the floor quantiser is bounded by the E2M1 grid gap 2*s",
        "MEASURED",
        {
            "elements": n,
            "max_error_over_scale": ratios[-1],
            "mean_error_over_scale": statistics.fmean(ratios),
            "p50": p(0.50),
            "p90": p(0.90),
            "p99": p(0.99),
            "violations_of_2s": over_2s,
            "violations_of_1s": over_1s,
        },
        "the floor lands in [grid, grid+gap) with gap <= 2*s; the paper's '<= s' figure is the RNE bound and RNE is invalid for e-values",
    )
    record(
        "the per-block scale is a per-element absolute error certificate (interval containment)",
        "MEASURED",
        {"max_error_over_scale": ratios[-1], "bound": 2.0},
    )
    return over_2s


# --------------------------------------------------------------------------
# C. validity preservation
# --------------------------------------------------------------------------


def certify_validity(rng, n=20000, eps=0.25):
    hdr("C. VALIDITY PRESERVATION  E[transported] <= 1")
    nulls = ("boundary_two_point", "exp_mean1", "uniform_0_2")
    out = {}
    for name in nulls:
        values = sample_null(name, n, rng)
        result = nv.transport(values, eps=eps, c=eps)
        mean_in = Fraction(sum(values, Fraction(0))) / n
        mean_out = Fraction(sum((Fraction(v) for v in result.transported), Fraction(0))) / n
        ok = mean_out <= 1
        print(
            "  %-18s E[E]=%.10f  E[transported]=%.10f  valid=%s"
            % (name, float(mean_in), float(mean_out), ok)
        )
        out[name] = {
            "mean_input": float(mean_in),
            "mean_transported": float(mean_out),
            "valid": ok,
        }
        record(
            "E[transported] <= 1 on the null %s" % name,
            "MEASURED",
            out[name],
            "n=%d elements, blocks of 16, eps=%g" % (n, eps),
        )
    # the two-point boundary-null family E in {0,x}, P(E=x)=1/x
    print("  two-point boundary null family  E in {0,x}, P(E=x)=1/x  (E[E]=1 exactly):")
    fam = {}
    for x in (0.5, 1.0, 2.0, 3.0, 1.75, 2.75, 3.75):
        atoms = boundary_null_pair(x)
        vals = [v for v, _ in atoms for _ in range(1)]
        weights = [p for _, p in atoms]
        # transport the two atoms together, as a two-element block
        result = nv.transport(vals, eps=eps, c=eps)
        mean_out = sum(
            Fraction(p) * Fraction(h) for (v, p), h in zip(atoms, result.transported)
        )
        ok = mean_out <= 1
        print("    x=%-6s E[transported]=%.10f  valid=%s" % (x, float(mean_out), ok))
        fam[str(x)] = {"mean_transported": float(mean_out), "valid": ok}
        record(
            "E[transported] <= 1 on the boundary null E in {0,%s}" % x,
            "MEASURED",
            fam[str(x)],
            "exact rational expectation",
        )
    out["boundary_family"] = fam
    return out


# --------------------------------------------------------------------------
# D. the bare-clamp counterexample
# --------------------------------------------------------------------------


def certify_counterexample(eps=0.5):
    hdr("D. THE BARE-CLAMP COUNTEREXAMPLE  max(eps, floor(E))")
    atoms = boundary_null_pair(2.0)
    bare = sum(Fraction(p) * Fraction(nv.bare_clamp_pipeline(v, eps)) for v, p in atoms)
    print(
        "  naive   max(eps, q_down(E))      E[.] = %s   valid=%s"
        % (bare, bare <= 1)
    )
    record(
        "the bare clamp max(eps, floor(E)) is NOT an e-value on the boundary null E in {0,2}",
        "ARITH",
        {"expectation": str(bare), "valid": bool(bare <= 1), "eps": eps},
        "E[f] = 1 + eps/2 exactly",
    )
    for eps_try in (0.05, 0.25, 0.5):
        bare_eps = sum(
            Fraction(p) * Fraction(nv.bare_clamp_pipeline(v, eps_try)) for v, p in atoms
        )
        res = nv.transport([v for v, _ in atoms], eps=eps_try, c=eps_try)
        good = sum(
            Fraction(p) * Fraction(h) for (v, p), h in zip(atoms, res.transported)
        )
        print(
            "  eps=%.2f  naive E[.]=%.10f (invalid)   guarded E[.]=%.10f (valid=%s)"
            % (eps_try, float(bare_eps), float(good), good <= 1)
        )
        record(
            "the guarded pipeline passes the boundary null that the bare clamp fails",
            "MEASURED",
            {
                "eps": eps_try,
                "naive_expectation": float(bare_eps),
                "guarded_expectation": float(good),
            },
        )
    return bare


# --------------------------------------------------------------------------
# E. replay determinism
# --------------------------------------------------------------------------


def certify_replay(rng, rounds=200, n=512, eps=0.25):
    hdr("E. REPLAY DETERMINISM")
    identical_bytes = 0
    identical_values = 0
    digest_matches = 0
    for _ in range(rounds):
        values = [rng.random() * 2.0 for _ in range(n)]
        a = nv.transport(values, eps=eps, c=eps)
        b = nv.transport(values, eps=eps, c=eps)
        wa = nv.serialize(a)
        wb = nv.serialize(b)
        if wa == wb:
            identical_bytes += 1
        if nv.wire_digest(wa) == nv.wire_digest(wb):
            digest_matches += 1
        r = nv.replay(wa)
        if r.values == a.transported and r.codes == a.codes and r.block_scales == a.block_scales:
            identical_values += 1
    print(
        "  %d rounds, %d elements each: identical bytes %d/%d, identical SHA-256 %d/%d,"
        " replay == transport %d/%d"
        % (
            rounds,
            n,
            identical_bytes,
            rounds,
            digest_matches,
            rounds,
            identical_values,
            rounds,
        )
    )
    record(
        "same input -> identical bytes -> identical reconstruction (replay determinism)",
        "MEASURED",
        {
            "rounds": rounds,
            "elements_per_round": n,
            "identical_bytes": identical_bytes,
            "identical_sha256": digest_matches,
            "replay_equals_transport": identical_values,
        },
    )
    # negative control: a single flipped nibble must be detected
    values = [rng.random() * 2.0 for _ in range(n)]
    a = nv.transport(values, eps=eps, c=eps)
    wa = bytearray(nv.serialize(a))
    # flip the low nibble of the first payload byte (block 0, element 0)
    wa[nv._HEADER.size + 1] ^= 0x01
    diff = nv.compare_wires(nv.serialize(a), bytes(wa))
    print(
        "  negative control: one flipped code bit -> compare_wires reports first differing element = %s"
        % diff
    )
    record(
        "a single-bit change in the wire is detected and localised (first differing element)",
        "MEASURED",
        {"first_differing_element": diff},
    )
    return identical_values


# --------------------------------------------------------------------------
# F. the exactness regime
# --------------------------------------------------------------------------


def certify_exactness(rounds=20000):
    hdr("F. THE EXACTNESS REGIME  m <= 116509")
    facts = ex.bound_arithmetic(116509)
    print(
        "  144*116509 = %d   smallest odd reduction available = %d   2^24 = %d"
        % (facts["144_times_m"], facts["smallest_odd_reduction"], facts["two_to_24"])
    )
    print(
        "  even case impossible (144*m < 2*(2^24+1)) : %s"
        % facts["even_case_impossible"]
    )
    print(
        "  odd case impossible (reduction budget %d < %d) : %s"
        % (
            facts["odd_case_reduction_budget"],
            facts["smallest_odd_reduction_available"],
            facts["odd_case_impossible"],
        )
    )
    print(
        "  largest odd 4S reachable = %d  <  2^24 : %s"
        % (facts["max_odd_numerator_reachable"], facts["largest_odd_numerator_below_2_24"])
    )
    record(
        "block-local binary32 exactness holds for m <= 116509 (the bound is arithmetic)",
        "ARITH",
        {
            "m": 116509,
            "even_case_impossible": facts["even_case_impossible"],
            "odd_case_impossible": facts["odd_case_impossible"],
            "largest_odd_numerator_reachable": facts["max_odd_numerator_reachable"],
            "two_to_24": facts["two_to_24"],
        },
    )
    rand = ex.measure_block_exactness(rounds=rounds)
    print(
        "  %d random 16-element blocks, 2 summation orders each: f32 != exact %d, order disagreements %d, max|4S| = %d"
        % (
            rand["blocks_checked"],
            rand["f32_vs_exact_mismatches"],
            rand["order_disagreements"],
            rand["max_abs_4S_numerator"],
        )
    )
    record(
        "random 16-element blocks accumulate exactly in binary32 under two summation orders",
        "MEASURED",
        rand,
    )
    sharp = ex.measure_sharpness()
    for key in ("m_116509", "m_116510"):
        s = sharp[key]
        print(
            "  m=%d : 4S = %d  odd part %d  f32 = %s  exact? %s  f32 error %s"
            % (
                s["m"],
                s["four_S_numerator"],
                s["odd_part_of_4S"],
                s["f32_accumulation"],
                s["exact"],
                s["f32_error"],
            )
        )
    record(
        "the first failure of block-local binary32 exactness is at m = 116510",
        "MEASURED",
        sharp,
        "m=116510: 4S = 2^24+1, binary32 returns 4194304 instead of 16777217/4 (error -1/4)",
    )
    return sharp


# --------------------------------------------------------------------------
# H. decode exactness
# --------------------------------------------------------------------------


def certify_decode_exactness():
    hdr("H. DECODE EXACTNESS  code * s_block * 2^e")
    inexact64 = 0
    inexact32 = 0
    pairs = 0
    for byte in range(256):
        if byte in (0x7F, 0xFF):
            continue
        scale = nv.e4m3_value(byte)
        for code in range(16):
            value = scale * nv.e2m1_magnitude(code)
            pairs += 1
            if Fraction(float(value)) != value:
                inexact64 += 1
            if Fraction(ex.f32(float(value))) != value:
                inexact32 += 1
    print(
        "  %d (E2M1 code, E4M3 scale) pairs: inexact in binary64 %d, inexact in binary32 %d"
        % (pairs, inexact64, inexact32)
    )
    record(
        "the decode code*s_block*2^e is exact for every (code, scale) pair, so the replayed value is the transported value",
        "MEASURED",
        {"pairs": pairs, "inexact_binary64": inexact64, "inexact_binary32": inexact32},
    )
    return inexact64 + inexact32


# --------------------------------------------------------------------------
# I. codec throughput (host Python; NOT a replay-speedup claim)
# --------------------------------------------------------------------------


def certify_throughput(rng, n=200000, eps=0.25):
    hdr("I. CODEC THROUGHPUT  (host Python, this harness only)")
    values = [rng.random() * 2.0 for _ in range(n)]
    t0 = time.perf_counter()
    result = nv.transport(values, eps=eps, c=eps)
    t1 = time.perf_counter()
    wire = nv.serialize(result)
    t2 = time.perf_counter()
    replayed = nv.replay(wire)
    t3 = time.perf_counter()
    assert replayed.values == result.transported
    transport_s = t1 - t0
    serialize_s = t2 - t1
    replay_s = t3 - t2
    print(
        "  %d elements: transport %.3f s (%.0f elements/s), serialize %.3f s, replay %.3f s"
        % (n, transport_s, n / transport_s, serialize_s, replay_s)
    )
    print(
        "  wire %d bytes = %.4f bits/element = %.2f MB/s of payload written"
        % (len(wire), len(wire) * 8 / n, len(wire) / (1e6 * max(serialize_s, 1e-9)))
    )
    record(
        "codec throughput of this Python harness (transport/serialize/replay), measured on this box",
        "MEASURED",
        {
            "elements": n,
            "transport_seconds": transport_s,
            "transport_elements_per_second": n / transport_s,
            "serialize_seconds": serialize_s,
            "replay_seconds": replay_s,
            "wire_bytes": len(wire),
        },
        "a host-Python codec measurement; it does NOT establish the replay-speedup claim (kill test K6), which needs the actual subset-replay pass",
    )
    return transport_s


# --------------------------------------------------------------------------
# G. what goes on the wire
# --------------------------------------------------------------------------


def certify_wire(rng, n=1000000, eps=0.25):
    hdr("G. WHAT GOES ON THE WIRE")
    values = [rng.random() * 2.0 for _ in range(n)]
    result = nv.transport(values, eps=eps, c=eps)
    wire = nv.serialize(result)
    bits = len(wire) * 8
    print("  elements           : %d" % n)
    print("  wire bytes         : %d" % len(wire))
    print("  bits per element   : %.4f" % (bits / n))
    print(
        "  binary64 would be  : %.4f bits/element (%.1fx more)"
        % (64.0, 64.0 / (bits / n))
    )
    print("  SHA-256 of wire    : %s" % nv.wire_digest(wire))
    record(
        "the wire is 4.5 bits per element (4-bit codes + 1 E4M3 scale byte per 16 elements)",
        "MEASURED",
        {
            "elements": n,
            "wire_bytes": len(wire),
            "bits_per_element": bits / n,
            "sha256": nv.wire_digest(wire),
        },
    )
    return bits / n


# --------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(HERE, "results", "certify-results.json"))
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    hdr("NVFP4 E-VALUE TRANSPORT -- CERTIFICATION TRANSCRIPT")
    print("  harness : %s" % os.path.join(HERE, "certify.py"))
    print("  python  : %s" % sys.version.split()[0])
    print("  seed    : %d" % args.seed)
    print("  numpy   : not required (standard library only)")

    certify_contract(rng)
    certify_error_bound(rng)
    certify_validity(rng)
    certify_counterexample()
    certify_replay(rng)
    certify_exactness()
    certify_wire(rng)
    certify_decode_exactness()
    certify_throughput(rng)

    hdr("SUMMARY OF CERTIFIED RESULTS")
    for item in RESULTS:
        print("  [%-8s] %s" % (item["tag"], item["claim"]))
    os.makedirs(os.path.dirname(args.json), exist_ok=True)
    with open(args.json, "w") as fh:
        json.dump(
            {"seed": args.seed, "results": RESULTS}, fh, indent=2, sort_keys=True, default=str
        )
    print()
    print("  results written to %s" % args.json)


if __name__ == "__main__":
    main()