"""Selection strategies. Both return organisms marked survived, with survival probabilities."""
from __future__ import annotations

import math
import random

from config import SimulationConfig
from src.models.organism import Organism


def threshold_probability(fitness: float, threshold: float, noise_sd: float) -> float:
    """P(fitness + noise >= threshold) for Gaussian phenotypic noise."""
    if noise_sd <= 0:
        return 1.0 if fitness >= threshold else 0.0
    return 0.5 * (1 + math.erf((fitness - threshold) / (noise_sd * math.sqrt(2))))


def threshold_selection(population: list[Organism], config: SimulationConfig,
                        rng: random.Random) -> None:
    """Survive when fitness plus noise clears the cutoff (55 in the project presentation)."""
    for organism in population:
        organism.survival_probability = threshold_probability(
            organism.fitness, config.fitness_threshold, config.phenotypic_noise_sd)
        noise = rng.gauss(0, config.phenotypic_noise_sd) if config.phenotypic_noise_sd > 0 else 0.0
        organism.survived = organism.fitness + noise >= config.fitness_threshold


def proportionate_selection(population: list[Organism], config: SimulationConfig,
                            rng: random.Random) -> None:
    """Roulette-style survival: probability proportional to fitness, capped at 1."""
    total = sum(organism.fitness for organism in population) or 1.0
    expected = config.proportionate_survival_fraction * len(population)
    for organism in population:
        organism.survival_probability = min(1.0, expected * organism.fitness / total)
        organism.survived = rng.random() < organism.survival_probability


STRATEGIES = {"threshold": threshold_selection, "proportionate": proportionate_selection}


def apply_selection(population: list[Organism], config: SimulationConfig,
                    rng: random.Random) -> tuple[list[Organism], int]:
    """Return (survivors, rescued). Rescue stops accidental collapse and is always counted."""
    try:
        STRATEGIES[config.selection_strategy](population, config, rng)
    except KeyError:
        raise ValueError(f"Unknown selection strategy: {config.selection_strategy}") from None
    survivors = [organism for organism in population if organism.survived]
    floor = max(2, math.ceil(config.min_survivor_fraction * len(population)))
    if config.allow_extinction or len(survivors) >= floor:
        return survivors, 0
    ranked = sorted((o for o in population if not o.survived), key=lambda o: o.fitness, reverse=True)
    rescued = ranked[:floor - len(survivors)]
    for organism in rescued:
        organism.survived = True
    return survivors + rescued, len(rescued)
