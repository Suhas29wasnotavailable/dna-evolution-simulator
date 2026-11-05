"""Record of a single mutation event."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class Mutation:
    organism_id: str
    generation: int
    mutation_type: str
    original_sequence: str
    modified_sequence: str
    position: int  # 1-based, matching the dataset's Mutation_Position
    original_nucleotide: str  # "-" for an insertion
    new_nucleotide: str  # "-" for a deletion
    fitness_delta: float
    impact: str  # Beneficial, Harmful or Neutral
    critical_hit: bool
    frameshift: bool
