"""Fitness model. Genetic score is a pure function of sequence and species.

Base is the score of the pre-mutation sequence; Beneficial and Harmful are the summed
positive and negative score changes caused by each mutation. So
Base + Beneficial - Harmful always equals the genetic score of the current sequence,
impact labels come from sequence context, and fitness differences are heritable.
"""
from __future__ import annotations

from config import SimulationConfig
from src.models.organism import Organism
from src.simulation.dna_generator import species_motifs


def critical_positions(config: SimulationConfig) -> list[tuple[int, int]]:
    """Critical regions as 0-based half-open indices on the reference length."""
    length = config.sequence_length
    return [(round(start * length), round(end * length))
            for start, end in config.fitness.critical_regions]


def _active_readings(sequence: str, species: str, config: SimulationConfig) -> list[tuple[int, int, int]]:
    """Best in-frame reading of each region as (first index, width, matched bases).

    Ties keep the offset nearest the nominal position, so an intact region is read in place.
    """
    readings = []
    offsets = sorted(config.fitness.frame_offsets, key=abs)
    for (start, end), motif in zip(critical_positions(config), species_motifs(species, config)):
        width = min(end - start, len(motif))
        best_first, best = start, -1
        for offset in offsets:
            first = start + offset
            if first < 0:
                continue
            matched = sum(a == b for a, b in zip(sequence[first:first + width], motif))
            if matched > best:
                best_first, best = first, matched
        readings.append((best_first, width, best))
    return readings


def is_critical(position: int, sequence: str, species: str, config: SimulationConfig) -> bool:
    """True when a 0-based position lies inside a critical region as currently read."""
    return any(first <= position < first + width
               for first, width, _ in _active_readings(sequence, species, config))


def motif_match(sequence: str, species: str, config: SimulationConfig) -> float:
    """Fraction of critical bases matching the motif, using the best in-frame reading."""
    readings = _active_readings(sequence, species, config)
    total = sum(width for _, width, _ in readings)
    return sum(matched for _, _, matched in readings) / total if total else 0.0


def genetic_score(sequence: str, species: str, config: SimulationConfig) -> float:
    """Genotype score: motif integrity minus a cost for drifting off the reference length."""
    cfg = config.fitness
    length_drift = abs(len(sequence) - config.sequence_length)
    return (cfg.genetic_floor + cfg.motif_weight * motif_match(sequence, species, config)
            - cfg.length_penalty_per_base * length_drift)


def classify_impact(delta: float, config: SimulationConfig) -> str:
    if delta > config.fitness.neutral_tolerance:
        return "Beneficial"
    if delta < -config.fitness.neutral_tolerance:
        return "Harmful"
    return "Neutral"


def evaluate_genetics(organism: Organism, parent_sequence: str, config: SimulationConfig) -> None:
    """Fill Base, Beneficial and Harmful from the pre-mutation sequence and mutation log."""
    organism.base_fitness = genetic_score(parent_sequence, organism.species, config)
    organism.beneficial_effect = sum(m.fitness_delta for m in organism.mutations if m.fitness_delta > 0)
    organism.harmful_effect = -sum(m.fitness_delta for m in organism.mutations if m.fitness_delta < 0)


def combine_fitness(organism: Organism, config: SimulationConfig) -> float:
    """Apply the project formula and clamp to the configured range."""
    total = (organism.base_fitness + organism.beneficial_effect - organism.harmful_effect
             + organism.interaction_effect + organism.environment_effect)
    organism.fitness = min(config.fitness.max_fitness, max(config.fitness.min_fitness, total))
    return organism.fitness
