"""Reproduction: fitness-weighted parents, same-species crossover, stable population size.

Generations do not overlap (Wright-Fisher style): survivors found the next generation
and then leave it. Indels make genomes unequal in length, so crossover uses one cut index
valid for both parents and takes the head of one and the tail of the other; the child
inherits the second parent's tail length. Pairs differing by more than
`max_crossover_length_gap` bases are incompatible, and the child is a clone.
"""
from __future__ import annotations

import random
from collections import defaultdict

from config import SimulationConfig
from src.models.organism import Organism


def crossover(first: str, second: str, cut: int) -> str:
    return first[:cut] + second[cut:]


def compatible(first: str, second: str, config: SimulationConfig) -> bool:
    return (abs(len(first) - len(second)) <= config.max_crossover_length_gap
            and min(len(first), len(second)) >= 2)


class ReproductionEngine:
    def __init__(self, config: SimulationConfig, rng: random.Random) -> None:
        self.config = config
        self.rng = rng

    def next_generation(self, survivors: list[Organism], generation: int) -> list[Organism]:
        """Create exactly population_size offspring; empty when there are no survivors."""
        if not survivors:
            return []
        weights = [max(organism.fitness, 1.0) for organism in survivors]
        mates: dict[str, list[Organism]] = defaultdict(list)
        for organism in survivors:
            mates[organism.species].append(organism)
        parents = self.rng.choices(survivors, weights, k=self.config.population_size)
        return [self._child(parent, mates[parent.species], generation, index)
                for index, parent in enumerate(parents, start=1)]

    def _child(self, parent: Organism, pool: list[Organism], generation: int, index: int) -> Organism:
        dna = parent.dna
        mate = None
        if len(pool) > 1 and self.rng.random() < self.config.crossover_probability:
            candidate = self.rng.choices(pool, [max(o.fitness, 1.0) for o in pool])[0]
            if candidate is not parent and compatible(dna, candidate.dna, self.config):
                mate = candidate
                cut = self.rng.randrange(1, min(len(dna), len(mate.dna)))
                dna = crossover(dna, mate.dna, cut)
        return Organism(
            organism_id=f"G{generation:03d}-{index:04d}", species=parent.species, dna=dna,
            generation=generation, parent_id=parent.organism_id,
            second_parent_id=mate.organism_id if mate else None,
            inherited_mutations=parent.mutation_count,
        )
