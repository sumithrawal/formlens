"""Confusion-weighted edit distance for batch numbers.

OCR on strips and bills confuses a few letter/digit pairs far more than anything else: 0/O, 1/I/L,
5/S, 8/B, 2/Z, 6/G. Swapping one of those costs CHEAP; any other substitution, insertion or deletion
costs 1. So "8NG022" vs "BNG022" is 0.25 apart (one likely misread), while "4NG022" vs "4NG023" is
1.0 apart (a genuinely different batch, often the next one off the same line).
"""
from __future__ import annotations

from itertools import combinations, product

from app.alerts.normalise import batch_norm

CHEAP = 0.25
GROUPS = ("0O", "1IL", "5S", "8B", "2Z", "6G")
_PARTNERS: dict[str, str] = {}
for g in GROUPS:
    for c in g:
        _PARTNERS[c] = _PARTNERS.get(c, "") + g.replace(c, "")


def sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    return CHEAP if b in _PARTNERS.get(a, "") else 1.0


def distance(a: str, b: str) -> float:
    """Weighted Levenshtein (substitution cost from sub_cost, insert/delete 1)."""
    prev = [float(j) for j in range(len(b) + 1)]
    for i, ca in enumerate(a, 1):
        cur = [float(i)] + [0.0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + sub_cost(ca, cb))
        prev = cur
    return prev[-1]


def cheap_variants(key: str, max_swaps: int = 2) -> set[str]:
    """Every batch_norm reachable with up to max_swaps cheap swaps (re-normalised: a swapped leading
    O -> 0 is then dropped, as batch_norm drops leading zeros). Used for an exact, indexed lookup."""
    pos = [i for i, c in enumerate(key) if c in _PARTNERS]
    out: set[str] = set()
    for k in range(1, max_swaps + 1):
        for idx in combinations(pos, k):
            for repl in product(*(_PARTNERS[key[i]] for i in idx)):
                s = list(key)
                for i, r in zip(idx, repl):
                    s[i] = r
                v = batch_norm("".join(s))
                if v and v != key:
                    out.add(v)
    return out


def cost(purchase_key: str, alert_key: str) -> float:
    """distance(), but a swap that batch_norm then shortens counts as the swap it was: a bill's "O4AB"
    (O misread for 0) vs the list's "4AB" (zero dropped) is one cheap swap, not a deletion."""
    d = distance(purchase_key, alert_key)
    for k in (1, 2):
        if d > k * CHEAP and alert_key in cheap_variants(purchase_key, k):
            return k * CHEAP
    return d
