"""NVFP4-style transport of e-values: guarded quantiser, wire format, replay.

Standard library only (no numpy required).  Everything that touches a rounding
decision is done in exact arithmetic (``fractions.Fraction``) so that the
validity argument of the guard-order lemma (``H <= (1-eps)*E + eps``) holds for
the *implemented* pipeline, not merely for the mathematical one.

Pipeline (the guard-order order, Corollary 1(a)):

    H = max(c, q_down_s( affine_guard_down(E) ) )

with

  * ``affine_guard_down(x)`` = the exact value ``(1-eps)*x + eps`` rounded
    DOWN to binary64 (theory note section 3.3: an RNE guard can round up by
    one ulp and break the pointwise contract),
  * ``q_down_s`` = the E2M1 (NVFP4) floor onto the block grid ``s*G``,
  * ``c`` a clamp with ``0 <= c <= eps``.

Wire format (little endian, 4.5 bits per element):

    header : magic "LNV4EVAL" | u16 version | u16 flags | u16 block_size
             | u32 n_blocks | u32 n_elements | f64 eps | f64 c | i32 s_global_exp
    block  : u8 s_block (E4M3 code) | 8 bytes of packed 4-bit E2M1 codes

``s_global`` is a power of two, so ``s_block * s_global`` is exact and the
decode ``code * s_block * s_global`` is bit-exact (theory note sections 3.3/3.4).

Reference: reports/theory-nvfp4-evalues.md (guard-order lemma, E2M1/E4M3
grids, the one-ulp guard counterexample), reports/paper-4bit-transport-reframe.md
(the wire format and the certificate).
"""

from __future__ import annotations

import hashlib
import math
import struct
from fractions import Fraction
from typing import Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "BLOCK_SIZE",
    "E2M1_POSITIVE_VALUES",
    "e2m1_decode",
    "e2m1_magnitude",
    "e2m1_encode_magnitude",
    "e4m3_value",
    "e4m3_floor",
    "E4M3_MIN_POSITIVE_BYTE",
    "E4M3_MAX_VALUE",
    "affine_guard_down",
    "affine_guard_exact",
    "floor_to_grid",
    "TransportResult",
    "ReplayResult",
    "transport",
    "serialize",
    "deserialize",
    "replay",
    "compare_wires",
    "wire_digest",
    "bare_clamp_pipeline",
    "guarded_pipeline_value",
]

# --------------------------------------------------------------------------
# E2M1 (NVFP4 element format): 16 codes, 4 bits each.
# --------------------------------------------------------------------------

BLOCK_SIZE = 16

#: positive magnitudes of the E2M1 grid, ascending.
E2M1_POSITIVE_VALUES: Tuple[Fraction, ...] = (
    Fraction(0),
    Fraction(1, 2),
    Fraction(1),
    Fraction(3, 2),
    Fraction(2),
    Fraction(3),
    Fraction(4),
    Fraction(6),
)


def e2m1_magnitude(code):
    """Exact non-negative magnitude of a 4-bit E2M1 code (0..15).

    Layout: ``sign`` (bit 3) | ``exp`` (bits 2..1) | ``mantissa`` (bit 0),
    2-bit exponent with bias 1 and a 1-bit mantissa.  Code 8 is ``-0.0``,
    a distinct bit pattern with the same magnitude as code 0.
    """
    if not 0 <= code <= 15:
        raise ValueError("E2M1 code out of range: %r" % (code,))
    exp = (code >> 1) & 0b11
    mant = code & 0b1
    if exp == 0:
        return Fraction(mant, 2)
    return (Fraction(1) + Fraction(mant, 2)) * (Fraction(2) ** (exp - 1))


def e2m1_decode(code):
    """Decode a 4-bit E2M1 code (0..15) to its exact value as a float."""
    sign = -1.0 if (code >> 3) & 1 else 1.0
    return sign * float(e2m1_magnitude(code))


def e2m1_encode_magnitude(value):
    """Encode a non-negative E2M1 grid value to its (non-negative) 4-bit code."""
    for idx, mag in enumerate(E2M1_POSITIVE_VALUES):
        if mag == value:
            return idx
    raise ValueError("%r is not on the E2M1 grid" % (value,))


# --------------------------------------------------------------------------
# E4M3 (OCP FP8 E4M3FN): the per-block scale.  254 finite codes.
# --------------------------------------------------------------------------

_E4M3_TABLE = []
for _b in range(256):
    if _b in (0x7F, 0xFF):  # NaN codes
        continue
    if _b & 0x80:  # negative code: the sign bit is bit 7
        continue
    _e = (_b >> 3) & 0xF
    _m = _b & 0b111
    if _e == 0:
        _v = Fraction(_m, 512)  # subnormal: mant * 2**-9
    else:
        _v = Fraction((8 + _m) * (Fraction(2) ** (_e - 7)), 8)
    _E4M3_TABLE.append((_v, _b))
_E4M3_TABLE.sort()

#: smallest strictly positive E4M3 value is 1/512 (byte 0x01).
E4M3_MIN_POSITIVE_BYTE = 0x01
#: largest finite E4M3 value is 448 (byte 0x7E).
E4M3_MAX_VALUE = Fraction(448)


def e4m3_value(byte):
    """Exact value of an E4M3 byte (raises for the two NaN codes).

    Bit 7 is the sign bit; the exponent field is bits 6..3 and the mantissa
    bits 2..0.  The largest finite magnitude is 448 (byte 0x7E); 0x7F and
    0xFF are NaN.
    """
    if byte in (0x7F, 0xFF):
        raise ValueError("E4M3 NaN code: %r" % (byte,))
    e = (byte >> 3) & 0xF
    m = byte & 0b111
    if e == 0:
        mag = Fraction(m, 512)
    else:
        mag = Fraction((8 + m) * (Fraction(2) ** (e - 7)), 8)
    return -mag if byte & 0x80 else mag


def e4m3_floor(target):
    """Largest finite E4M3 code whose value is <= ``target`` (a floor).

    ``target`` must be non-negative; the result is 0 (value 0) when
    ``target < 1/512``.
    """
    if target < 0:
        raise ValueError("target must be non-negative")
    best = 0
    best_value = Fraction(0)
    for value, byte in _E4M3_TABLE:
        if value > target:
            break
        if value > best_value:
            best = byte
            best_value = value
    return best


# --------------------------------------------------------------------------
# The guard.
# --------------------------------------------------------------------------


def affine_guard_exact(x, eps):
    """Exact rational value of the affine guard ``(1-eps)*x + eps``."""
    return (Fraction(1) - Fraction(eps)) * Fraction(x) + Fraction(eps)


def affine_guard_down(x, eps):
    """Affine guard rounded DOWN to binary64.

    The theory note (sections 3.3 and 4.2) shows that an RNE-computed guard can
    exceed the exact guard by one ulp, which is enough to break the pointwise
    contract ``H <= (1-eps)*E + eps``.  This implementation is exact in
    rationals and then rounds toward ``-inf``, so the returned value is
    guaranteed to be ``<= affine_guard_exact(x, eps)``.
    """
    if x < 0 or not math.isfinite(x):
        raise ValueError("e-values must be finite and non-negative")
    exact = affine_guard_exact(x, eps)
    value = float(exact)
    if Fraction(value) > exact:
        value = math.nextafter(value, -math.inf)
    return value


# --------------------------------------------------------------------------
# The E2M1 floor onto a scaled grid.
# --------------------------------------------------------------------------


def floor_to_grid(y, scale):
    """Floor ``y`` onto the grid ``scale * G`` (G = E2M1 magnitudes).

    Returns ``(code, value)`` with ``value <= y`` and ``value`` the largest
    such grid point.  All comparisons are exact (``scale`` and ``y`` are
    converted to rationals), so the floor never rounds up.
    """
    if y < 0:
        raise ValueError("y must be non-negative")
    fy = Fraction(y)
    best_code = 0
    best_value = Fraction(0)
    for idx, mag in enumerate(E2M1_POSITIVE_VALUES):
        candidate = scale * mag
        if candidate <= fy and candidate > best_value:
            best_code = idx
            best_value = candidate
    return best_code, best_value


def bare_clamp_pipeline(x, eps, scale=None):
    """The naive pipeline ``max(eps, q_down(x))`` -- the known counterexample.

    Used only by the certification harness, to exhibit the failure.
    """
    if scale is None:
        scale = Fraction(1)
    _, value = floor_to_grid(x, scale)
    return max(eps, float(value))


def guarded_pipeline_value(x, eps, c, scale):
    """``max(c, q_down_s(affine_guard_down(x)))`` for a fixed scale."""
    guarded = affine_guard_down(x, eps)
    _, value = floor_to_grid(guarded, scale)
    return max(c, float(value))


# --------------------------------------------------------------------------
# Transport.
# --------------------------------------------------------------------------


class TransportResult:
    """Everything the transport produced, plus everything needed to certify it."""

    __slots__ = (
        "evals",
        "guarded",
        "codes",
        "block_scales",
        "s_global_exp",
        "block_size",
        "eps",
        "c",
        "decoded",
        "transported",
        "scales",
    )

    def __init__(self, **kw):
        for key in self.__slots__:
            setattr(self, key, kw[key])

    @property
    def n_blocks(self):
        return len(self.block_scales)

    @property
    def n_elements(self):
        return len(self.evals)

    @property
    def bits_per_element(self):
        header_bits = 64 + 16 + 16 + 16 + 32 + 32 + 64 + 64 + 32
        payload_bits = self.n_blocks * (8 + 4 * self.block_size)
        return (header_bits + payload_bits) / max(self.n_elements, 1)


def _global_exponent(amax):
    """Smallest integer ``e`` with ``amax <= 448*6*2**e``.

    ``s_global = 2**e`` is a power of two (theory note sections 3.3/3.4: a
    general binary32 global scale makes the decode inexact and is a validity
    hazard).
    """
    if amax <= 0:
        return 0
    ratio = Fraction(amax) / (E4M3_MAX_VALUE * 6)
    e = ratio.numerator.bit_length() - ratio.denominator.bit_length()
    while Fraction(E4M3_MAX_VALUE * 6) * Fraction(2) ** e < Fraction(amax):
        e += 1
    while e > -400 and (
        Fraction(E4M3_MAX_VALUE * 6) * Fraction(2) ** (e - 1) >= Fraction(amax)
    ):
        e -= 1
    return e


def transport(evals, eps=0.25, c=None, block_size=BLOCK_SIZE):
    """Transport a stream of e-values through the guarded NVFP4 pipeline.

    ``evals`` must be finite and non-negative; the caller is responsible for
    the null hypothesis that ``E[E] <= 1`` (the harness checks it).
    """
    if not 0.0 < eps < 1.0:
        raise ValueError("eps must lie in (0,1)")
    if c is None:
        c = eps
    if not 0.0 <= c <= eps:
        raise ValueError("the clamp must satisfy 0 <= c <= eps (Prop. 3)")
    if block_size <= 0 or block_size % 2:
        raise ValueError("block_size must be a positive even number")

    values = [float(x) for x in evals]
    for x in values:
        if not math.isfinite(x) or x < 0.0:
            raise ValueError("e-value must be finite and non-negative: %r" % (x,))

    guarded = [affine_guard_down(x, eps) for x in values]

    # per-tensor power-of-two global scale
    amax = max(guarded) if guarded else 0.0
    s_global_exp = _global_exponent(amax)
    two_exp = Fraction(2) ** s_global_exp

    codes = []
    block_scales = []
    scales = []
    decoded = []

    for start in range(0, len(values), block_size):
        chunk = guarded[start : start + block_size]
        block_amax = max(chunk) if chunk else 0.0
        if block_amax <= 0.0:
            s_block_byte = 0
        else:
            target = Fraction(block_amax) / (6 * two_exp)
            s_block_byte = e4m3_floor(target)
            if s_block_byte == 0:
                # anti-degeneracy: a zero scale would destroy the error
                # certificate for a non-zero block.  Take the smallest
                # strictly positive E4M3 value; 6*s >= block_amax still holds
                # because target < 1/512 there.
                s_block_byte = E4M3_MIN_POSITIVE_BYTE
        scale = e4m3_value(s_block_byte) * two_exp
        block_scales.append(s_block_byte)
        scales.append(scale)
        for y in chunk:
            code, value = floor_to_grid(y, scale)
            codes.append(code)
            decoded.append(float(value))

    transported = [max(c, d) for d in decoded]

    # the last block may be short: pad the *codes* with the zero code so that
    # the wire format always carries whole blocks.  The element count in the
    # header records the true length; the padding is dropped on replay.
    padded = len(block_scales) * block_size
    if len(codes) < padded:
        codes.extend([0] * (padded - len(codes)))

    return TransportResult(
        evals=values,
        guarded=guarded,
        codes=codes,
        block_scales=block_scales,
        s_global_exp=s_global_exp,
        block_size=block_size,
        eps=float(eps),
        c=float(c),
        decoded=decoded,
        transported=transported,
        scales=scales,
    )


# --------------------------------------------------------------------------
# Wire format.
# --------------------------------------------------------------------------

MAGIC = b"LNV4EVAL"
VERSION = 1
_HEADER = struct.Struct("<8sHHHII ddi".replace(" ", ""))


def _pack_nibbles(codes):
    out = bytearray()
    for i in range(0, len(codes), 2):
        lo = codes[i] & 0xF
        hi = codes[i + 1] & 0xF
        out.append((hi << 4) | lo)
    return bytes(out)


def _unpack_nibbles(raw, count):
    out = []
    for byte in raw:
        out.append(byte & 0xF)
        out.append((byte >> 4) & 0xF)
    return out[:count]


def serialize(result):
    """Serialise a transport result to the wire format (deterministic bytes)."""
    header = _HEADER.pack(
        MAGIC,
        VERSION,
        0,
        result.block_size,
        result.n_blocks,
        result.n_elements,
        result.eps,
        result.c,
        result.s_global_exp,
    )
    payload = bytearray()
    for b, scale_byte in enumerate(result.block_scales):
        chunk = result.codes[b * result.block_size : (b + 1) * result.block_size]
        payload.append(scale_byte)
        payload += _pack_nibbles(chunk)
    return header + bytes(payload)


class ReplayResult:
    """The result of replaying a wire payload."""

    __slots__ = (
        "eps",
        "c",
        "s_global_exp",
        "block_size",
        "codes",
        "block_scales",
        "decoded",
        "values",
        "n_elements",
    )

    def __init__(self, **kw):
        for key in self.__slots__:
            setattr(self, key, kw[key])


def deserialize(wire):
    """Parse the wire format back into codes, scales and values."""
    if len(wire) < _HEADER.size:
        raise ValueError("wire too short")
    (
        magic,
        version,
        flags,
        block_size,
        n_blocks,
        n_elements,
        eps,
        c,
        s_global_exp,
    ) = _HEADER.unpack(wire[: _HEADER.size])
    if magic != MAGIC:
        raise ValueError("bad magic")
    if version != VERSION:
        raise ValueError("unsupported version %r" % (version,))
    if flags != 0:
        raise ValueError("unknown flags")
    if block_size <= 0 or block_size % 2:
        raise ValueError("bad block size")
    body = wire[_HEADER.size :]
    expected = n_blocks * (1 + block_size // 2)
    if len(body) != expected:
        raise ValueError("payload length %d != expected %d" % (len(body), expected))

    two_exp = Fraction(2) ** s_global_exp
    codes = []
    block_scales = []
    decoded = []
    offset = 0
    for _ in range(n_blocks):
        scale_byte = body[offset]
        offset += 1
        raw = body[offset : offset + block_size // 2]
        offset += block_size // 2
        scale = e4m3_value(scale_byte) * two_exp
        block_scales.append(scale_byte)
        chunk = _unpack_nibbles(raw, block_size)
        codes.extend(chunk)
        for code in chunk:
            decoded.append(float(scale * e2m1_magnitude(code)))
    if not (0 <= n_elements <= len(codes)):
        raise ValueError("element count mismatch")
    codes = codes[:n_elements]
    decoded = decoded[:n_elements]

    values = [max(c, d) for d in decoded]
    return ReplayResult(
        eps=eps,
        c=c,
        s_global_exp=s_global_exp,
        block_size=block_size,
        codes=codes,
        block_scales=block_scales,
        decoded=decoded,
        values=values,
        n_elements=n_elements,
    )


def replay(wire):
    """Replay a wire payload: bytes -> transported e-values."""
    return deserialize(wire)


def compare_wires(wire_a, wire_b):
    """First differing element index between two wire payloads, or ``None``.

    This is the ``tick-tape``-style "first differing tick" comparison applied
    to a transported e-value stream.
    """
    a = deserialize(wire_a)
    b = deserialize(wire_b)
    if a.block_scales != b.block_scales:
        for i, (x, y) in enumerate(zip(a.block_scales, b.block_scales)):
            if x != y:
                return i * a.block_size
        return min(len(a.codes), len(b.codes))
    for i, (x, y) in enumerate(zip(a.codes, b.codes)):
        if x != y:
            return i
    return None


def wire_digest(wire):
    """SHA-256 hex digest of the wire payload (the determinism certificate)."""
    return hashlib.sha256(wire).hexdigest()