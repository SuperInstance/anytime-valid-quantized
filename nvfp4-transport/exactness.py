"""Block-local binary32 exactness for E2M1 dot products (Proposition 4).

Reproduces, from scratch and with exact arithmetic, the tight bound
``m <= 116509`` of the theory note (section 6.3) and measures it: the
binary32 accumulation of a block-local E2M1 dot product is exact for every
reduction order up to 116509 terms, and the first failure is at 116510.

Standard library only.  ``f32`` is emulated with ``struct`` (round-to-nearest
even), so the results do not depend on numpy being installed.
"""

from __future__ import annotations

import random
import struct
from fractions import Fraction
from typing import List, Sequence, Tuple

#: E2M1 magnitudes k/2 with k in {0,1,2,3,4,6,8,12}.
K_MAGNITUDES = (0, 1, 2, 3, 4, 6, 8, 12)


def f32(x):
    """Round a Python float to binary32 (round-to-nearest-even)."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_sum(values: Sequence[float]) -> float:
    """Accumulate in binary32, rounding to binary32 after every addition."""
    acc = 0.0
    for v in values:
        acc = f32(acc + v)
    return acc


def exact_sum(values: Sequence[Fraction]) -> Fraction:
    """Exact rational sum."""
    total = Fraction(0)
    for v in values:
        total += v
    return total


def product_set() -> List[int]:
    """The set ``P = {k*k' : k,k' in K}`` (non-negative products)."""
    return sorted({a * b for a in K_MAGNITUDES for b in K_MAGNITUDES})


def bound_arithmetic(m: int = 116509) -> dict:
    """The arithmetic of the Proposition-4 proof, as executable assertions.

    A dyadic ``N/4`` is representable in binary32 iff the odd part of ``N`` is
    ``< 2**24``.  With ``|N| <= 144*m``:
      * an even ``N`` with odd part ``>= 2**24`` needs ``|N| >= 33554434``;
      * an odd ``N`` with odd part ``>= 2**24`` needs ``|N| >= 16777217``,
        i.e. a reduction of at least ``144*m - 16777217`` from the all-144
        configuration, and the smallest *odd* available reduction is 135.
    """
    p = product_set()
    reductions = sorted({144 - q for q in p})
    odd_reductions = [r for r in reductions if r % 2 == 1]
    max_n = 144 * m
    facts = {
        "m": m,
        "max_product": 144,
        "product_set": p,
        "reductions": reductions,
        "smallest_odd_reduction": odd_reductions[0] if odd_reductions else None,
        "144_times_m": max_n,
        "two_to_24": 2 ** 24,
        # even N with odd part >= 2**24 would need |N| >= 2*(2**24+1)
        "even_obstruction_threshold": 2 * (2 ** 24 + 1),
        "even_case_impossible": max_n < 2 * (2 ** 24 + 1),
        # odd N with odd part >= 2**24 would need a reduction <= 79
        "odd_case_reduction_budget": max_n - (2 ** 24 + 1),
        "smallest_odd_reduction_available": odd_reductions[0] if odd_reductions else None,
    }
    facts["odd_case_impossible"] = (
        facts["odd_case_reduction_budget"] < facts["smallest_odd_reduction_available"]
    )
    facts["max_odd_numerator_reachable"] = max_n - facts["smallest_odd_reduction_available"]
    facts["largest_odd_numerator_below_2_24"] = (
        facts["max_odd_numerator_reachable"] < 2 ** 24
    )
    return facts


def crafted_configuration(m: int) -> List[Tuple[Fraction, Fraction]]:
    """The sharpness configuration of the theory note (section 6.3).

    For ``m = 116510``: 116508 pairs of ``(6,6)``, one pair ``(1/2,1/2)`` and
    one pair ``(4,4)``.  For any ``m`` the list is truncated/extended to that
    length.
    """
    pairs = [(Fraction(6), Fraction(6))] * (m - 2)
    pairs.append((Fraction(1, 2), Fraction(1, 2)))
    pairs.append((Fraction(4), Fraction(4)))
    return pairs


def measure_block_exactness(rounds: int = 20000, seed: int = 20261229) -> dict:
    """Measure block-local binary32 exactness on random 16-element blocks."""
    rng = random.Random(seed)
    grid = [Fraction(k, 2) for k in K_MAGNITUDES]
    mismatches = 0
    order_disagreements = 0
    max_abs_numerator = 0
    checked = 0
    for _ in range(rounds):
        a = [rng.choice(grid) for _ in range(16)]
        b = [rng.choice(grid) for _ in range(16)]
        terms = [x * y for x, y in zip(a, b)]
        exact = exact_sum(terms)
        forward = f32_sum([float(t) for t in terms])
        backward = f32_sum([float(t) for t in reversed(terms)])
        checked += 1
        if Fraction(forward) != exact:
            mismatches += 1
        if forward != backward:
            order_disagreements += 1
        numerator = abs(exact.numerator * 4)
        max_abs_numerator = max(max_abs_numerator, numerator)
    return {
        "blocks_checked": checked,
        "f32_vs_exact_mismatches": mismatches,
        "order_disagreements": order_disagreements,
        "max_abs_4S_numerator": max_abs_numerator,
        "two_to_24": 2 ** 24,
    }


def measure_sharpness() -> dict:
    """Measure the two crafted configurations at m = 116509 and m = 116510."""
    out = {}
    for m in (116509, 116510):
        pairs = crafted_configuration(m)
        terms = [x * y for x, y in pairs]
        exact = exact_sum(terms)
        acc = f32_sum([float(t) for t in terms])
        four_S = exact * 4
        out["m_%d" % m] = {
            "m": m,
            "four_S_numerator": four_S.numerator,
            "exact_sum": str(exact),
            "f32_accumulation": acc,
            "exact": Fraction(acc) == exact,
            "f32_error": Fraction(acc) - exact,
            "odd_part_of_4S": _odd_part(four_S.numerator),
            "representable_in_binary32": _odd_part(four_S.numerator) < 2 ** 24,
        }
    return out


def _odd_part(n: int) -> int:
    n = abs(n)
    while n and n % 2 == 0:
        n //= 2
    return n