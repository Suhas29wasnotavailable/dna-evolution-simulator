import random

from config import SimulationConfig
from src.models.organism import Organism
from src.simulation.natural_selection import apply_selection, threshold_probability


def population(*scores):
    return [Organism(f"O{i}", "A", "ATGC", fitness=s) for i, s in enumerate(scores)]


def test_threshold_boundary_matches_dataset_rule():
    config = SimulationConfig(phenotypic_noise_sd=0)
    group = population(54, 55, 56)
    survivors, rescued = apply_selection(group, config, random.Random(1))
    assert [o.fitness for o in survivors] == [55, 56]
    assert rescued == 0


def test_survival_probability_rises_with_fitness():
    assert threshold_probability(40, 55, 5.6) < threshold_probability(55, 55, 5.6) == 0.5
    assert threshold_probability(55, 55, 5.6) < threshold_probability(70, 55, 5.6)


def test_rescue_prevents_collapse_and_is_counted():
    config = SimulationConfig(phenotypic_noise_sd=0, fitness_threshold=97)
    survivors, rescued = apply_selection(population(*range(100)), config, random.Random(1))
    assert len(survivors) == 5
    assert rescued == 2
    assert min(o.fitness for o in survivors) == 95


def test_extinction_is_allowed_when_requested():
    config = SimulationConfig(phenotypic_noise_sd=0, fitness_threshold=99, allow_extinction=True)
    survivors, rescued = apply_selection(population(1, 2, 3), config, random.Random(1))
    assert survivors == [] and rescued == 0


def test_proportionate_selection_favours_fit_organisms():
    config = SimulationConfig(selection_strategy="proportionate")
    group = population(*([10] * 100 + [90] * 100))
    survivors, _ = apply_selection(group, config, random.Random(2))
    fit = sum(o.fitness == 90 for o in survivors)
    assert fit > (len(survivors) - fit) * 3
