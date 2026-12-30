"""Tests for the NVFP4 e-value transport harness.

Run:  cd ~/fleet-handoff/data/nvfp4-transport && python3 -m pytest -q
"""

from __future__ import annotations

import math
import os
import random
import sys
from fractions import Fraction

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import exactness as ex  # noqa: E402
import nvfp4_transport as nv  # noqa: E402

EPS = 0.25


def boundary_null_expectation(f, x=2.0):
    """E[f] for the two-point boundary null E in {0,x}, P(E=x)=1/x (E[E]=1)."""
    fx = Fraction(x)
    p = 1 / fx
    return (1 - p) * Fraction(f(0.0)) + p * Fraction(f(x))


# --------------------------------------------------------------------------
# the grid and the codec
# --------------------------------------------------------------------------


def test_e2m1_grid_values():
    assert [float(v) for v in nv.E2M1_POSITIVE_VALUES] == [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
    ]


def test_e2m1_code_round_trip():
    for code in range(16):
        value = nv.e2m1_decode(code)
        mag = nv.e2m1_magnitude(code)
        if code & 8:  # negative code
            assert value == -float(mag)
        else:
            assert value == float(mag)
            assert nv.e2m1_encode_magnitude(mag) == code


def test_e2m1_negative_zero_is_a_distinct_code():
    assert nv.e2m1_decode(8) == 0.0
    assert math.copysign(1.0, nv.e2m1_decode(8)) == -1.0
    # -0.0 == 0.0 numerically, but they are different bit patterns
    assert math.copysign(1.0, nv.e2m1_decode(8)) != math.copysign(1.0, nv.e2m1_decode(0))


def test_e4m3_floor_is_downward():
    assert nv.e4m3_value(nv.e4m3_floor(Fraction(100))) == 96  # 64*(1+m/8), m=4
    assert nv.e4m3_value(nv.e4m3_floor(Fraction(1, 1024))) == 0
    assert nv.e4m3_value(nv.e4m3_floor(Fraction(1, 512))) == Fraction(1, 512)
    assert nv.e4m3_value(nv.e4m3_floor(Fraction(1000))) == 448


def test_e4m3_has_254_finite_codes():
    codes = [b for b in range(256) if b not in (0x7F, 0xFF)]
    assert len(codes) == 254
    assert max(nv.e4m3_value(b) for b in codes) == 448
    assert min(v for v in (nv.e4m3_value(b) for b in codes) if v > 0) == Fraction(1, 512)
    # bit 7 is the sign bit
    assert nv.e4m3_value(0x80) == Fraction(0)
    assert nv.e4m3_value(0xFE) == Fraction(-448)


def test_floor_to_grid_is_downward_and_on_the_grid():
    scale = Fraction(1, 4)
    for y in [0.0, 0.1, 0.25, 0.3, 1.0, 1.5, 1.6, 6.0, 100.0]:
        code, value = nv.floor_to_grid(y, scale)
        assert value <= Fraction(y)
        assert value == scale * nv.e2m1_magnitude(code)


# --------------------------------------------------------------------------
# the contract
# --------------------------------------------------------------------------


@pytest.mark.parametrize("eps", [0.05, 0.25, 0.5])
def test_pointwise_contract_holds_on_samples(eps):
    rng = random.Random(1234)
    values = [rng.random() * 3.0 for _ in range(2000)]
    result = nv.transport(values, eps=eps, c=eps)
    for x, h in zip(result.evals, result.transported):
        assert Fraction(h) <= nv.affine_guard_exact(x, eps)


@pytest.mark.parametrize("eps", [0.05, 0.25, 0.5])
def test_guard_is_computed_downward(eps):
    rng = random.Random(99)
    for _ in range(500):
        x = rng.random() * 10.0
        assert Fraction(nv.affine_guard_down(x, eps)) <= nv.affine_guard_exact(x, eps)


def test_clamp_above_eps_is_refused():
    with pytest.raises(ValueError):
        nv.transport([1.0, 2.0], eps=0.25, c=0.5)


def test_negative_and_non_finite_inputs_are_refused():
    with pytest.raises(ValueError):
        nv.transport([1.0, -1.0])
    with pytest.raises(ValueError):
        nv.transport([1.0, float("inf")])


def test_transported_values_are_non_negative_and_at_least_c():
    rng = random.Random(7)
    values = [rng.random() for _ in range(100)]
    result = nv.transport(values, eps=0.25, c=0.25)
    for h in result.transported:
        assert h >= 0.25


# --------------------------------------------------------------------------
# the counterexample
# --------------------------------------------------------------------------


@pytest.mark.parametrize("eps", [0.05, 0.25, 0.5])
def test_bare_clamp_fails_on_the_boundary_null(eps):
    f = lambda x: nv.bare_clamp_pipeline(x, eps)  # noqa: E731
    expectation = boundary_null_expectation(f)
    assert expectation > 1
    assert expectation == 1 + Fraction(eps) / 2


def test_guarded_pipeline_passes_the_same_boundary_null():
    eps = 0.5
    result = nv.transport([0.0, 2.0], eps=eps, c=eps)
    expectation = sum(
        Fraction(p) * Fraction(h)
        for h, p in zip(result.transported, [Fraction(1, 2), Fraction(1, 2)])
    )
    assert expectation <= 1


def test_bare_clamp_and_guarded_pipeline_agree_that_only_one_fails():
    eps = 0.25
    bare = boundary_null_expectation(lambda x: nv.bare_clamp_pipeline(x, eps))
    guarded = nv.transport([0.0, 2.0], eps=eps, c=eps)
    g = sum(
        Fraction(p) * Fraction(h)
        for h, p in zip(guarded.transported, [Fraction(1, 2), Fraction(1, 2)])
    )
    assert bare > 1 >= g


# --------------------------------------------------------------------------
# the error certificate
# --------------------------------------------------------------------------


def test_per_block_error_is_bounded_by_two_scales():
    rng = random.Random(2024)
    values = [rng.random() * 2.0 for _ in range(4096)]
    result = nv.transport(values, eps=EPS, c=EPS)
    for b, scale in enumerate(result.scales):
        chunk = result.guarded[b * result.block_size : (b + 1) * result.block_size]
        dec = result.decoded[b * result.block_size : (b + 1) * result.block_size]
        for y, d in zip(chunk, dec):
            assert y - d >= 0.0  # the floor is downward
            if scale > 0:
                assert (y - d) <= 2.0 * float(scale) + 1e-12


def test_floor_never_exceeds_the_input():
    rng = random.Random(5)
    values = [rng.random() * 5.0 for _ in range(1000)]
    result = nv.transport(values, eps=EPS, c=EPS)
    for y, d in zip(result.guarded, result.decoded):
        assert d <= y


# --------------------------------------------------------------------------
# storage and replay
# --------------------------------------------------------------------------


def test_same_input_gives_identical_bytes():
    rng = random.Random(31337)
    values = [rng.random() * 2.0 for _ in range(777)]
    a = nv.serialize(nv.transport(values, eps=EPS, c=EPS))
    b = nv.serialize(nv.transport(values, eps=EPS, c=EPS))
    assert a == b
    assert nv.wire_digest(a) == nv.wire_digest(b)


def test_replay_reconstructs_the_transported_values_exactly():
    rng = random.Random(4242)
    values = [rng.random() * 2.0 for _ in range(512)]
    result = nv.transport(values, eps=EPS, c=EPS)
    wire = nv.serialize(result)
    replayed = nv.replay(wire)
    assert replayed.codes == result.codes
    assert replayed.block_scales == result.block_scales
    assert replayed.values == result.transported
    assert replayed.decoded == result.decoded


def test_wire_is_four_and_a_half_bits_per_element():
    rng = random.Random(8)
    values = [rng.random() * 2.0 for _ in range(16000)]
    result = nv.transport(values, eps=EPS, c=EPS)
    wire = nv.serialize(result)
    payload = len(wire) - nv._HEADER.size
    assert payload == result.n_blocks * 9  # 1 scale byte + 8 nibble bytes
    assert 4.5 <= result.bits_per_element < 4.6


def test_a_single_bit_change_is_detected_and_localised():
    rng = random.Random(11)
    values = [rng.random() * 2.0 for _ in range(64)]
    result = nv.transport(values, eps=EPS, c=EPS)
    wire = bytearray(nv.serialize(result))
    wire[nv._HEADER.size + 3] ^= 0x08  # flip one code bit in block 0
    diff = nv.compare_wires(nv.serialize(result), bytes(wire))
    assert diff is not None
    assert 0 <= diff < result.block_size


def test_identical_wires_compare_equal():
    rng = random.Random(12)
    values = [rng.random() * 2.0 for _ in range(64)]
    wire = nv.serialize(nv.transport(values, eps=EPS, c=EPS))
    assert nv.compare_wires(wire, wire) is None


def test_short_last_block_round_trips():
    values = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    result = nv.transport(values, eps=EPS, c=EPS)
    wire = nv.serialize(result)
    replayed = nv.replay(wire)
    assert replayed.values == result.transported
    assert replayed.n_elements == len(values)


def test_corrupt_wire_is_rejected():
    result = nv.transport([1.0, 2.0], eps=EPS, c=EPS)
    wire = nv.serialize(result)
    with pytest.raises(ValueError):
        nv.replay(b"NOPE" + wire[4:])
    with pytest.raises(ValueError):
        nv.replay(wire[:-1])


# --------------------------------------------------------------------------
# validity on nulls
# --------------------------------------------------------------------------


@pytest.mark.parametrize("null", ["boundary_two_point", "exp_mean1", "uniform_0_2"])
def test_transported_mean_is_at_most_one_on_sampled_nulls(null):
    import certify

    rng = random.Random(20261229)
    values = certify.sample_null(null, 4000, rng)
    result = nv.transport(values, eps=EPS, c=EPS)
    mean = Fraction(sum((Fraction(v) for v in result.transported), Fraction(0))) / len(values)
    assert mean <= 1


def test_transported_mean_is_at_most_one_on_the_boundary_null_family():
    for x in (0.5, 1.0, 2.0, 3.0, 1.75, 2.75, 3.75):
        result = nv.transport([0.0, x], eps=EPS, c=EPS)
        p = 1 / Fraction(x)
        expectation = sum(
            Fraction(pp) * Fraction(h)
            for h, pp in zip(result.transported, [1 - p, p])
        )
        assert expectation <= 1


# --------------------------------------------------------------------------
# the exactness regime
# --------------------------------------------------------------------------


def test_exactness_bound_arithmetic():
    facts = ex.bound_arithmetic(116509)
    assert facts["even_case_impossible"]
    assert facts["odd_case_impossible"]
    assert facts["largest_odd_numerator_below_2_24"]


def test_random_blocks_accumulate_exactly():
    stats = ex.measure_block_exactness(rounds=200, seed=1)
    assert stats["f32_vs_exact_mismatches"] == 0
    assert stats["order_disagreements"] == 0


def test_exactness_holds_at_116509_and_fails_at_116510():
    sharp = ex.measure_sharpness()
    assert sharp["m_116509"]["exact"] is True
    assert sharp["m_116509"]["f32_error"] == 0
    assert sharp["m_116510"]["exact"] is False
    assert sharp["m_116510"]["f32_error"] == Fraction(-1, 4)
    assert sharp["m_116510"]["four_S_numerator"] == 2 ** 24 + 1


def test_decode_is_exact_for_every_code_and_scale():
    pairs = 0
    for byte in range(256):
        if byte in (0x7F, 0xFF):
            continue
        scale = nv.e4m3_value(byte)
        for code in range(16):
            value = scale * nv.e2m1_magnitude(code)
            assert Fraction(float(value)) == value
            assert Fraction(ex.f32(float(value))) == value
            pairs += 1
    assert pairs == 4064