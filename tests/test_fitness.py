from dataclasses import replace

import pytest

from config import SimulationConfig
from src.models.organism import Organism
from src.simulation.environment import environmental_effect
from src.simulation.fitness_evaluator import (classify_impact, combine_fitness, evaluate_genetics,
                                              genetic_score, motif_match)

CONFIG = SimulationConfig()
PERFECT_A = "TTGATTTTCCAT"  # GAT at index 2, CCA at index 8


def test_perfect_motif_scores_maximum():
    assert motif_match(PERFECT_A, "A", CONFIG) == 1.0
    assert genetic_score(PERFECT_A, "A", CONFIG) == CONFIG.fitness.genetic_floor + CONFIG.fitness.motif_weight


def test_fitness_formula_components_add_up():
    organism = Organism("X", "A", PERFECT_A, base_fitness=50, beneficial_effect=8, harmful_effect=3,
                        interaction_effect=5, environment_effect=-2)
    assert combine_fitness(organism, CONFIG) == 58


def test_fitness_is_clamped():
    high = Organism("X", "A", PERFECT_A, base_fitness=200)
    low = Organism("Y", "A", PERFECT_A, base_fitness=-200)
    assert combine_fitness(high, CONFIG) == CONFIG.fitness.max_fitness
    assert combine_fitness(low, CONFIG) == CONFIG.fitness.min_fitness


def test_impact_classification_uses_delta():
    assert classify_impact(5, CONFIG) == "Beneficial"
    assert classify_impact(-5, CONFIG) == "Harmful"
    assert classify_impact(0, CONFIG) == "Neutral"


def test_noncritical_substitution_is_neutral_but_critical_is_harmful():
    assert genetic_score("ATGATTTTCCAT", "A", CONFIG) == genetic_score(PERFECT_A, "A", CONFIG)
    assert genetic_score("TTCATTTTCCAT", "A", CONFIG) < genetic_score(PERFECT_A, "A", CONFIG)


def test_frameshift_hurts_more_than_in_frame_indel():
    frameshift = PERFECT_A[:6] + "A" + PERFECT_A[6:]  # +1 shifts the downstream CCA
    in_frame = PERFECT_A[:6] + "AAA" + PERFECT_A[6:]  # +3 keeps it readable
    assert motif_match(frameshift, "A", CONFIG) < motif_match(in_frame, "A", CONFIG)
    assert motif_match(in_frame, "A", CONFIG) == 1.0


def test_base_plus_effects_equals_current_genetic_score():
    import random
    from src.simulation.mutation_engine import MutationEngine
    config = SimulationConfig(mutation_rate=0.3)
    rng = random.Random(9)
    organism = Organism("X", "A", PERFECT_A)
    MutationEngine(config, rng).mutate(organism)
    evaluate_genetics(organism, PERFECT_A, config)
    total = organism.base_fitness + organism.beneficial_effect - organism.harmful_effect
    assert total == pytest.approx(genetic_score(organism.dna, "A", config), abs=0.01)


def test_environment_response_differs_by_gc_and_species():
    gc_rich = Organism("X", "A", "GCGCGCGCGCGC", environment="Cold")
    at_rich = Organism("Y", "A", "ATATATATATAT", environment="Cold")
    assert environmental_effect(gc_rich, 50, CONFIG) > environmental_effect(at_rich, 50, CONFIG)
    species_b = replace(gc_rich, organism_id="Z", species="B")
    assert environmental_effect(species_b, 50, CONFIG) > environmental_effect(gc_rich, 50, CONFIG)


def test_critical_flag_follows_the_active_reading():
    from src.simulation.fitness_evaluator import is_critical
    shifted = "TTTTTGATTCCA"  # GAT is read at index 5 (+3), not at the nominal index 2
    assert is_critical(5, shifted, "A", CONFIG)
    assert not is_critical(2, shifted, "A", CONFIG)
    assert is_critical(2, PERFECT_A, "A", CONFIG)


def test_every_substitution_changing_score_is_flagged_critical():
    import random
    from src.simulation.mutation_engine import MutationEngine
    config = SimulationConfig(mutation_rate=0.3, mutation_type_weights={"Substitution": 1.0})
    rng = random.Random(4)
    engine = MutationEngine(config, rng)
    from src.simulation.dna_generator import random_sequence
    for _ in range(300):
        organism = Organism("X", "A", random_sequence(12, rng))
        engine.mutate(organism)
        assert all(m.critical_hit for m in organism.mutations if m.fitness_delta != 0)
