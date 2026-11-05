"""Environment assignment and the interpretable adaptation rules."""
from __future__ import annotations

import random

from config import ENVIRONMENTS, SimulationConfig
from src.models.organism import Organism


def assign_environments(population: list[Organism], generation: int, config: SimulationConfig,
                        rng: random.Random) -> None:
    mode = config.environment_mode
    if mode == "mixed":
        names = list(config.environment.mixed_weights)
        weights = list(config.environment.mixed_weights.values())
        for organism in population:
            organism.environment = rng.choices(names, weights)[0]
        return
    if mode == "cycling":
        current = ENVIRONMENTS[(generation - 1) // config.environment_cycle_period % len(ENVIRONMENTS)]
    elif mode in ENVIRONMENTS:
        current = mode
    else:
        raise ValueError(f"Unknown environment mode: {mode}")
    for organism in population:
        organism.environment = current


def environmental_effect(organism: Organism, population_genetic_mean: float,
                         config: SimulationConfig) -> float:
    """Offset, GC-compatibility term, species response, and pressure-specific costs.

    GC is one contributor among several; it never determines fitness on its own.
    """
    cfg = config.environment
    env = organism.environment
    gc_term = cfg.gc_slopes[env] * (organism.gc - cfg.gc_reference)
    gc_term = max(-cfg.max_abs_gc_effect, min(cfg.max_abs_gc_effect, gc_term))
    effect = cfg.offsets[env] + gc_term + cfg.species_offsets.get((organism.species, env), 0.0)
    if env == "Resource Scarcity":
        extra_bases = max(0, organism.length - config.sequence_length)
        effect -= cfg.scarcity_cost_per_extra_base * extra_bases
    elif env == "High Competition":
        genetic = organism.base_fitness + organism.beneficial_effect - organism.harmful_effect
        effect -= cfg.competition_weakness_penalty * max(0.0, population_genetic_mean - genetic)
    return effect
