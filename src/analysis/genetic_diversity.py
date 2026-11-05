"""Genetic diversity metrics for a set of (possibly unequal-length) sequences."""
from __future__ import annotations

import math
from collections import Counter


def positional_entropy(sequences: list[str]) -> float:
    """Mean Shannon entropy in bits per aligned position (0 = fixed, 2 = maximum for 4 bases)."""
    if not sequences:
        return 0.0
    longest = max(len(s) for s in sequences)
    total = 0.0
    for position in range(longest):
        counts = Counter(s[position] for s in sequences if position < len(s))
        size = sum(counts.values())
        total += -sum(c / size * math.log2(c / size) for c in counts.values())
    return total / longest if longest else 0.0


def diversity_metrics(sequences: list[str]) -> dict[str, float]:
    return {
        "Genetic_Diversity": positional_entropy(sequences),
        "Unique_Genotype_Fraction": len(set(sequences)) / len(sequences) if sequences else 0.0,
    }
