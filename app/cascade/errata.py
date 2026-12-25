"""FUNSD gold errata (data/funsd_errata.csv): the "audited" score next to the "official" one.

The official FUNSD score is the headline. The audited score swaps in corrected gold values for
the fields listed in the errata file. Only fields where the model disagreed with the official gold
(and was machine-accepted) were checked against the scans, so the audited score is biased upward:
errors that happen to go against the model elsewhere were never looked for.
"""
from __future__ import annotations

import csv
from collections.abc import Mapping
from pathlib import Path

ERRATA = Path("data/funsd_errata.csv")


def load_errata(path: str | Path = ERRATA) -> dict[tuple[str, str], str]:
    """{(form stem, field name): audited gold value}."""
    p = Path(path)
    if not p.exists():
        return {}
    lines = [ln for ln in p.read_text().splitlines() if ln and not ln.startswith("#")]
    return {(r["form"], r["field"]): r["audited_gold"] for r in csv.DictReader(lines)}


def audited(gold: Mapping[str, str], form: str, errata: Mapping[tuple[str, str], str]) -> dict[str, str]:
    """One form's gold values with the errata applied (fields not in the errata are unchanged)."""
    return {k: errata.get((form, k), v) for k, v in gold.items()}
