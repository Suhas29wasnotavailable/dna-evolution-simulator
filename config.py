"""Central configuration: every scoring rule and simulation parameter lives here.

Values marked [dataset] were estimated from Synthetic_DNA_Evolution_Dataset.xlsx by
ordinary least squares; `output/reports/dataset_validation.txt` reprints that evidence
on every run. Values marked [assumption] are modelling choices the dataset cannot
determine. All of it describes a simplified synthetic model, not real organisms.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "data" / "Synthetic_DNA_Evolution_Dataset.xlsx"
OUTPUT_DIR = PROJECT_ROOT / "output"

NUCLEOTIDES = ("A", "T", "G", "C")
MUTATION_TYPES = ("Substitution", "Insertion", "Deletion")
ENVIRONMENTS = ("Cold", "Normal", "Hot", "High Competition", "Resource Scarcity")
INTERACTIONS = ("Cooperation", "Competition", "Isolation", "Symbiosis")
EXPECTED_COLUMNS = (
    "Organism_ID", "Species", "DNA_Sequence", "Mutation_Type", "Mutation_Position",
    "Mutation_Count", "GC_Content", "Critical_Region_Hit", "Environment",
    "Interaction_Type", "Fitness_Score", "Survival_Status",
)


@dataclass(frozen=True)
class FitnessConfig:
    """Fitness = Base + Beneficial - Harmful + Interaction + Environmental Adaptation."""

    min_fitness: float = 0.0
    max_fitness: float = 100.0

    # Genetic score: floor + motif_weight * (fraction of critical bases matching the motif)
    # [assumption] scaled so one critical base is worth ~8 points, in the range of the
    # dataset's critical-region effect (-14.4 for a hit), and so a random genome starts
    # near the dataset mean fitness of 47.9.
    genetic_floor: float = 32.0
    motif_weight: float = 48.0
    # Critical regions as (start, end) fractions of the reference length: two codons on a
    # 12-base genome. The dataset does not define them (hits occur at every position).
    critical_regions: tuple[tuple[float, float], ...] = ((2 / 12, 5 / 12), (8 / 12, 11 / 12))
    # Codon-aware anchoring: a region may be read at these offsets, so an in-frame (3-base)
    # indel keeps function while an out-of-frame one loses it. This is the frameshift rule.
    frame_offsets: tuple[int, ...] = (-3, 0, 3)
    species_motifs: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {"A": ("GAT", "CCA"), "B": ("TGC", "AAG")}
    )
    length_penalty_per_base: float = 1.5  # sequence-stability cost per base off reference
    neutral_tolerance: float = 0.75  # |delta| at or below this is classified Neutral


@dataclass(frozen=True)
class EnvironmentConfig:
    """Environmental Adaptation = offset + gc_slope * (GC - gc_reference) + extra rules."""

    gc_reference: float = 0.5
    offsets: dict[str, float] = field(default_factory=lambda: {
        "Cold": 2.4, "Normal": 0.0, "Hot": -2.1, "High Competition": -1.3,  # [dataset]
        # [assumption] the dataset estimate is +0.7, but the specification asks for
        # scarcity to add survival pressure, so this deliberately departs from it.
        "Resource Scarcity": -2.0,
    })
    gc_slopes: dict[str, float] = field(default_factory=lambda: {  # [dataset] rounded
        "Cold": 60.0, "Normal": 10.0, "Hot": 35.0,
        "High Competition": -10.0, "Resource Scarcity": 35.0,
    })
    species_offsets: dict[tuple[str, str], float] = field(default_factory=lambda: {
        ("B", "Cold"): 2.8, ("A", "Cold"): -2.8,  # [dataset] B outperforms A in Cold
    })
    max_abs_gc_effect: float = 15.0
    scarcity_cost_per_extra_base: float = 1.5  # longer genomes cost more when scarce
    competition_weakness_penalty: float = 0.3  # per point below the population genetic mean

    # Used when the environment mode is "mixed". [dataset] category frequencies.
    mixed_weights: dict[str, float] = field(default_factory=lambda: {
        "Cold": 46, "Normal": 42, "Hot": 44, "High Competition": 39, "Resource Scarcity": 29,
    })


@dataclass(frozen=True)
class InteractionConfig:
    """Organism-level bonuses/penalties plus ecosystem-level pressures."""

    weights: dict[str, float] = field(default_factory=lambda: {  # [dataset] frequencies
        "Cooperation": 50, "Competition": 50, "Isolation": 51, "Symbiosis": 49,
    })
    cooperation_bonus: float = 11.5  # [dataset] +11.6
    # Pair contest; the two values average -4, matching the [dataset] estimate of -4.2.
    competition_loser_penalty: float = 6.0
    competition_winner_penalty: float = 2.0
    # [assumption] the dataset shows almost no symbiosis gain (raw +0.7); the specification
    # requires a mutual bonus, so a small one is used.
    symbiosis_bonus: float = 2.0
    # [assumption] ecosystem mechanics absent from the spreadsheet's categories.
    dominance_share: float = 0.60  # share above which the majority suppresses the minority
    dominance_penalty: float = 6.0  # penalty when one species holds the entire population
    resource_overlap_penalty: float = 3.0  # niche overlap cost in resource-limited environments
    resource_limited_environments: tuple[str, ...] = ("High Competition", "Resource Scarcity")


@dataclass(frozen=True)
class SimulationConfig:
    population_size: int = 200
    sequence_length: int = 12
    num_species: int = 2
    generations: int = 50
    seed: int = 42
    use_dataset_founders: bool = True  # False generates founders from scratch

    # Per-base probability per generation; 0.05 gives ~0.6 mutations per organism.
    mutation_rate: float = 0.05
    mutation_type_weights: dict[str, float] = field(default_factory=lambda: {
        "Substitution": 47, "Insertion": 60, "Deletion": 42,  # [dataset] frequencies
    })
    indel_length_weights: tuple[float, float, float] = (0.6, 0.2, 0.2)  # 1, 2 or 3 bases
    min_sequence_length: int = 6
    max_sequence_length: int = 30

    # "mixed", "cycling", or one environment name for the whole population.
    environment_mode: str = "mixed"
    environment_cycle_period: int = 5
    # None uses InteractionConfig.weights; a category name forces everyone into it.
    forced_interaction: str | None = None

    selection_strategy: str = "threshold"  # or "proportionate"
    fitness_threshold: float = 55.0  # cutoff reported in the project presentation
    # [dataset] residual SD of the regression; makes survival stochastic near the cutoff.
    phenotypic_noise_sd: float = 5.6
    proportionate_survival_fraction: float = 0.5  # expected survivors for roulette selection
    min_survivor_fraction: float = 0.05  # rescue floor; set allow_extinction to disable
    allow_extinction: bool = False

    crossover_probability: float = 0.7
    max_crossover_length_gap: int = 3  # larger gaps are treated as incompatible
    record_history: bool = True  # experiments disable this to save memory

    fitness: FitnessConfig = field(default_factory=FitnessConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    interaction: InteractionConfig = field(default_factory=InteractionConfig)


# Experiments are deliberately shorter than the main run: 30 generations is past the
# adaptive phase, and replicates give more information than extra generations.
EXPERIMENT_GENERATIONS = 30
EXPERIMENT_REPLICATES = 10
