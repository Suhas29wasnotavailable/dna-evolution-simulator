"""Substitution, insertion and deletion operators, with full per-event logging."""
from __future__ import annotations

import random

from config import MUTATION_TYPES, NUCLEOTIDES, SimulationConfig
from src.models.mutation import Mutation
from src.models.organism import Organism
from src.simulation.fitness_evaluator import classify_impact, genetic_score, is_critical


def substitute(sequence: str, position: int, base: str) -> str:
    """Replace one base; the new base must differ from the original."""
    if base == sequence[position]:
        raise ValueError("A substitution must change the nucleotide")
    return sequence[:position] + base + sequence[position + 1:]


def insert(sequence: str, position: int, bases: str) -> str:
    return sequence[:position] + bases + sequence[position:]


def delete(sequence: str, position: int, length: int) -> str:
    return sequence[:position] + sequence[position + length:]


class MutationEngine:
    def __init__(self, config: SimulationConfig, rng: random.Random) -> None:
        self.config = config
        self.rng = rng
        self.type_names = [t for t in MUTATION_TYPES if config.mutation_type_weights.get(t, 0) > 0]
        self.type_weights = [config.mutation_type_weights[t] for t in self.type_names]

    def mutate(self, organism: Organism) -> None:
        """Apply a binomial number of mutations (one trial per base) to an organism."""
        count = sum(self.rng.random() < self.config.mutation_rate for _ in range(organism.length))
        for _ in range(count):
            organism.mutations.append(self._apply_one(organism))

    def _apply_one(self, organism: Organism) -> Mutation:
        kind = self.rng.choices(self.type_names, self.type_weights)[0]
        before = organism.dna
        if kind == "Insertion" and len(before) >= self.config.max_sequence_length:
            kind = "Substitution"
        if kind == "Deletion" and len(before) <= self.config.min_sequence_length:
            kind = "Substitution"

        indel_length = 0
        if kind == "Substitution":
            position = self.rng.randrange(len(before))
            original = before[position]
            new = self.rng.choice([b for b in NUCLEOTIDES if b != original])
            after = substitute(before, position, new)
        elif kind == "Insertion":
            # Clamp to the room left, as deletions do: a 3-base insertion one base below the
            # maximum used to overshoot it by two.
            room = self.config.max_sequence_length - len(before)
            indel_length = min(self.rng.choices((1, 2, 3), self.config.indel_length_weights)[0], room)
            position = self.rng.randrange(len(before) + 1)
            original = "-"
            new = "".join(self.rng.choices(NUCLEOTIDES, k=indel_length))
            after = insert(before, position, new)
        else:
            room = len(before) - self.config.min_sequence_length
            indel_length = min(self.rng.choices((1, 2, 3), self.config.indel_length_weights)[0], room)
            position = self.rng.randrange(len(before) - indel_length + 1)
            original = before[position:position + indel_length]
            new = "-"
            after = delete(before, position, indel_length)

        organism.dna = after
        delta = (genetic_score(after, organism.species, self.config)
                 - genetic_score(before, organism.species, self.config))
        return Mutation(
            organism_id=organism.organism_id, generation=organism.generation,
            mutation_type=kind, original_sequence=before, modified_sequence=after,
            position=position + 1, original_nucleotide=original, new_nucleotide=new,
            fitness_delta=round(delta, 4), impact=classify_impact(delta, self.config),
            critical_hit=(is_critical(position, before, organism.species, self.config)
                          or is_critical(position, after, organism.species, self.config)),
            frameshift=kind != "Substitution" and indel_length % 3 != 0,
        )
