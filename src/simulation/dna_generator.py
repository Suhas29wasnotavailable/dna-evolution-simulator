"""Founder population creation: from the supplied dataset or from scratch."""
from __future__ import annotations

import random

import pandas as pd

from config import NUCLEOTIDES, SimulationConfig
from src.models.organism import Organism


def species_names(count: int) -> list[str]:
    return [chr(ord("A") + index) for index in range(count)]


def random_sequence(length: int, rng: random.Random) -> str:
    return "".join(rng.choices(NUCLEOTIDES, k=length))


def species_motifs(species: str, config: SimulationConfig) -> tuple[str, ...]:
    """Target motif per critical region; species beyond A/B get a stable derived motif."""
    known = config.fitness.species_motifs.get(species)
    if known:
        return known
    rng = random.Random(f"motif-{species}")
    return tuple(random_sequence(3, rng) for _ in config.fitness.critical_regions)


def generate_population(config: SimulationConfig, rng: random.Random) -> list[Organism]:
    """Create genetically diverse synthetic founders, balanced across species."""
    names = species_names(config.num_species)
    return [
        Organism(
            organism_id=f"S{index + 1:04d}",
            species=names[index % len(names)],
            dna=random_sequence(config.sequence_length, rng),
        )
        for index in range(config.population_size)
    ]


def population_from_dataset(
    dataset: pd.DataFrame, config: SimulationConfig, rng: random.Random
) -> list[Organism]:
    """Use dataset organisms as generation-1 founders, topping up synthetically if needed.

    The spreadsheet supplies only starting genomes: it has no generational history, so
    nothing after this point is treated as observed data.
    """
    rows = dataset.to_dict("records")
    if config.population_size < len(rows):
        rows = rng.sample(rows, config.population_size)
    founders = [
        Organism(organism_id=str(row["Organism_ID"]), species=str(row["Species"]),
                 dna=str(row["DNA_Sequence"]))
        for row in rows
    ]
    extra = config.population_size - len(founders)
    if extra > 0:
        names = species_names(config.num_species)
        founders.extend(
            Organism(organism_id=f"S{index + 1:04d}", species=names[index % len(names)],
                     dna=random_sequence(config.sequence_length, rng))
            for index in range(extra)
        )
    return founders
