import random

import pytest

from config import NUCLEOTIDES, SimulationConfig
from src.models.organism import Organism
from src.simulation.dna_generator import generate_population, random_sequence
from src.simulation.mutation_engine import MutationEngine, delete, insert, substitute


def test_generated_dna_is_valid_and_unique_ids():
    config = SimulationConfig(population_size=50, sequence_length=20)
    population = generate_population(config, random.Random(1))
    assert len({o.organism_id for o in population}) == 50
    assert all(len(o.dna) == 20 and set(o.dna) <= set(NUCLEOTIDES) for o in population)


def test_substitution_matches_spec_example():
    assert substitute("ATCG", 2, "G") == "ATGG"


def test_substitution_must_change_base():
    with pytest.raises(ValueError):
        substitute("ATCG", 2, "C")


def test_insertion_matches_spec_example():
    assert insert("ATCG", 1, "T") == "ATTCG"


def test_deletion_matches_spec_example():
    assert delete("ATCG", 1, 1) == "ACG"


@pytest.mark.parametrize("kind", ["Substitution", "Insertion", "Deletion"])
def test_engine_logs_consistent_records(kind):
    config = SimulationConfig(mutation_rate=1.0, mutation_type_weights={kind: 1.0})
    rng = random.Random(3)
    organism = Organism("X", "A", random_sequence(12, rng))
    start = organism.dna
    MutationEngine(config, rng).mutate(organism)
    assert organism.mutations
    assert organism.mutations[0].original_sequence == start
    assert organism.mutations[-1].modified_sequence == organism.dna
    for earlier, later in zip(organism.mutations, organism.mutations[1:]):
        assert earlier.modified_sequence == later.original_sequence
    assert all(m.impact in {"Beneficial", "Harmful", "Neutral"} for m in organism.mutations)
    assert all(m.mutation_type == kind or m.mutation_type == "Substitution" for m in organism.mutations)


def test_length_limits_are_respected():
    config = SimulationConfig(mutation_rate=1.0, mutation_type_weights={"Deletion": 1.0})
    rng = random.Random(5)
    organism = Organism("X", "A", random_sequence(12, rng))
    engine = MutationEngine(config, rng)
    for _ in range(5):
        engine.mutate(organism)
    assert len(organism.dna) >= config.min_sequence_length


def test_insertions_never_exceed_the_maximum_length():
    # A 3-base insertion at max_sequence_length - 1 used to reach max + 2.
    config = SimulationConfig(mutation_rate=1.0, mutation_type_weights={"Insertion": 1.0})
    for seed in range(50):
        rng = random.Random(seed)
        organism = Organism("X", "A", random_sequence(config.max_sequence_length - 6, rng))
        engine = MutationEngine(config, rng)
        for _ in range(3):
            engine.mutate(organism)
        assert all(len(m.modified_sequence) <= config.max_sequence_length for m in organism.mutations), seed
