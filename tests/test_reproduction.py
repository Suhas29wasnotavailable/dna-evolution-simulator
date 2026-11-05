import random

from config import SimulationConfig
from src.models.organism import Organism
from src.simulation.reproduction import ReproductionEngine, compatible, crossover


def survivors():
    return [Organism(f"P{i}", "A" if i % 2 else "B", "ATGCATGCATGC", fitness=60) for i in range(10)]


def test_population_size_is_maintained():
    config = SimulationConfig(population_size=50)
    children = ReproductionEngine(config, random.Random(1)).next_generation(survivors(), 2)
    assert len(children) == 50
    assert len({c.organism_id for c in children}) == 50


def test_offspring_track_parents_and_species():
    parents = survivors()
    children = ReproductionEngine(SimulationConfig(), random.Random(1)).next_generation(parents, 2)
    by_id = {p.organism_id: p for p in parents}
    assert all(by_id[c.parent_id].species == c.species for c in children)
    assert all(c.second_parent_id is None or by_id[c.second_parent_id].species == c.species for c in children)
    assert all(c.generation == 2 for c in children)


def test_crossover_with_unequal_lengths():
    assert crossover("AAAA", "TTTTTT", 2) == "AATTTT"


def test_incompatible_lengths_are_rejected():
    config = SimulationConfig()
    assert compatible("A" * 12, "A" * 14, config)
    assert not compatible("A" * 12, "A" * 20, config)


def test_no_survivors_no_offspring():
    assert ReproductionEngine(SimulationConfig(), random.Random(1)).next_generation([], 2) == []
