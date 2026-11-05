from dataclasses import replace

import pandas as pd
import pytest

from config import DATASET_PATH, SimulationConfig
from src.analysis.dataset_analysis import analyze_dataset
from src.simulation.evolution_engine import EvolutionEngine
from src.utils.data_loader import load_dataset
from src.utils.validators import is_valid_dna, validate_dataset


@pytest.fixture(scope="module")
def dataset():
    return load_dataset(DATASET_PATH)


def test_dataset_loads_with_none_labels_intact(dataset):
    assert dataset.shape == (200, 12)
    assert (dataset["Mutation_Type"] == "None").sum() == 51
    assert dataset.isna().sum().sum() == 0


def test_dataset_validation_flags_known_inconsistencies(dataset):
    report = validate_dataset(dataset)
    assert report["passed"]
    assert report["logical"]["Mutation_Type None but Mutation_Count > 0"] == 41
    assert report["logical"]["Survival disagrees with Fitness >= threshold"] == 0


def test_validator_catches_corruption(dataset):
    broken = dataset.copy()
    broken.loc[0, "DNA_Sequence"] = "ATXG"
    assert not validate_dataset(broken)["passed"]
    assert not is_valid_dna("ATXG")


def test_presentation_numbers_reproduce(dataset):
    assert analyze_dataset(dataset).presentation_check["Match"].all()


def test_same_seed_is_reproducible(dataset):
    config = SimulationConfig(generations=8)
    first = EvolutionEngine(config, dataset).run().generation_stats
    second = EvolutionEngine(config, dataset).run().generation_stats
    pd.testing.assert_frame_equal(first, second)


def test_different_seed_differs(dataset):
    config = SimulationConfig(generations=8)
    first = EvolutionEngine(config, dataset).run().generation_stats
    second = EvolutionEngine(replace(config, seed=7), dataset).run().generation_stats
    assert not first["Average_Fitness"].equals(second["Average_Fitness"])


def test_population_constant_and_fitness_bounded(dataset):
    stats = EvolutionEngine(SimulationConfig(generations=15), dataset).run().generation_stats
    assert (stats["Population"] == 200).all()
    assert stats["Max_Fitness"].max() <= 100 and stats["Min_Fitness"].min() >= 0


def test_selection_raises_fitness(dataset):
    stats = EvolutionEngine(SimulationConfig(generations=30), dataset).run().generation_stats
    assert stats["Average_Fitness"].tail(5).mean() > stats["Average_Fitness"].iloc[0]


def test_synthetic_founders_with_other_length_and_three_species():
    config = SimulationConfig(population_size=60, sequence_length=24, num_species=3, generations=5)
    result = EvolutionEngine(config).run()
    assert len(result.generation_stats) == 5
    assert result.initial_population["Species"].nunique() == 3


def test_extinction_mode_records_collapse(dataset):
    config = SimulationConfig(generations=10, fitness_threshold=99, phenotypic_noise_sd=0,
                              allow_extinction=True)
    assert EvolutionEngine(config, dataset).run().collapsed_at is not None
