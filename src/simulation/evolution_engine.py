"""The generational loop: mutation, fitness, interaction, selection, reproduction, analytics."""
from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields

import pandas as pd

from config import ENVIRONMENTS, INTERACTIONS, MUTATION_TYPES, SimulationConfig
from src.analysis.genetic_diversity import diversity_metrics
from src.models.mutation import Mutation
from src.models.organism import Organism
from src.simulation.dna_generator import generate_population, population_from_dataset
from src.simulation.environment import assign_environments, environmental_effect
from src.simulation.fitness_evaluator import combine_fitness, evaluate_genetics
from src.simulation.interaction_engine import InteractionEngine
from src.simulation.mutation_engine import MutationEngine
from src.simulation.natural_selection import apply_selection
from src.simulation.reproduction import ReproductionEngine


@dataclass
class SimulationResult:
    config: SimulationConfig
    generation_stats: pd.DataFrame
    initial_population: pd.DataFrame
    final_population: pd.DataFrame
    organism_history: pd.DataFrame
    mutation_history: pd.DataFrame
    extinction_events: list[dict] = field(default_factory=list)
    total_rescued: int = 0
    collapsed_at: int | None = None


class EvolutionEngine:
    def __init__(self, config: SimulationConfig, dataset: pd.DataFrame | None = None) -> None:
        self.config = config
        self.dataset = dataset
        # Each stage has its own stream, so changing one parameter does not reshuffle the
        # random draws of unrelated stages between compared scenarios.
        streams = {name: random.Random(f"{config.seed}-{name}") for name in
                   ("founders", "mutation", "environment", "interaction", "selection", "reproduction")}
        self.streams = streams
        self.mutator = MutationEngine(config, streams["mutation"])
        self.interactions = InteractionEngine(config, streams["interaction"])
        self.reproduction = ReproductionEngine(config, streams["reproduction"])

    def _founders(self) -> list[Organism]:
        cfg = self.config
        usable = (cfg.use_dataset_founders and self.dataset is not None
                  and cfg.sequence_length == 12 and cfg.num_species == 2)
        if usable:
            return population_from_dataset(self.dataset, cfg, self.streams["founders"])
        return generate_population(cfg, self.streams["founders"])

    def _run_generation(self, population: list[Organism], generation: int) -> None:
        """Mutate, score and select one generation in place."""
        cfg = self.config
        parent_sequences = [organism.dna for organism in population]
        for organism in population:
            self.mutator.mutate(organism)
        for organism, parent_sequence in zip(population, parent_sequences):
            evaluate_genetics(organism, parent_sequence, cfg)
        assign_environments(population, generation, cfg, self.streams["environment"])
        self.interactions.apply(population)
        genetic_mean = sum(o.base_fitness + o.beneficial_effect - o.harmful_effect
                           for o in population) / len(population)
        for organism in population:
            organism.environment_effect = environmental_effect(organism, genetic_mean, cfg)
            combine_fitness(organism, cfg)

    def run(self, on_generation: Callable[[dict], None] | None = None) -> SimulationResult:
        cfg = self.config
        population = self._founders()
        all_species = sorted({organism.species for organism in population})
        extinct: set[str] = set()
        stats: list[dict] = []
        history: list[dict] = []
        mutation_log: list[Mutation] = []
        extinctions: list[dict] = []
        rescued_total = 0
        collapsed_at = None
        initial = final = None

        for generation in range(1, cfg.generations + 1):
            self._run_generation(population, generation)
            if generation == 1:
                initial = pd.DataFrame([o.to_record() for o in population])
            survivors, rescued = apply_selection(population, cfg, self.streams["selection"])
            rescued_total += rescued

            record = self._statistics(population, survivors, generation, rescued, all_species)
            stats.append(record)
            if cfg.record_history:
                history.extend(o.to_record() for o in population)
                mutation_log.extend(m for o in population for m in o.mutations)
            final = population

            for species in all_species:
                if species not in extinct and record[f"Species_{species}_Survivors"] == 0 \
                        and not any(o.species == species for o in survivors):
                    extinct.add(species)
                    extinctions.append({"Species": species, "Generation": generation})
            if on_generation:
                on_generation(record)
            if not survivors:
                collapsed_at = generation
                break
            population = self.reproduction.next_generation(survivors, generation + 1)

        return SimulationResult(
            config=cfg, generation_stats=pd.DataFrame(stats), initial_population=initial,
            final_population=pd.DataFrame([o.to_record() for o in final]),
            organism_history=pd.DataFrame(history),
            mutation_history=pd.DataFrame([asdict(m) for m in mutation_log],
                                          columns=[f.name for f in fields(Mutation)]),
            extinction_events=extinctions, total_rescued=rescued_total, collapsed_at=collapsed_at,
        )

    def _statistics(self, population: list[Organism], survivors: list[Organism], generation: int,
                    rescued: int, all_species: list[str]) -> dict:
        size = len(population)
        fitness = [organism.fitness for organism in population]
        mutations = [m for organism in population for m in organism.mutations]
        impacts = Counter(m.impact for m in mutations)
        types = Counter(m.mutation_type for m in mutations)
        environments = Counter(organism.environment for organism in population)
        interactions = Counter(organism.interaction_type for organism in population)
        record = {
            "Generation": generation, "Population": size, "Survivors": len(survivors),
            "Offspring": self.config.population_size if survivors else 0,
            "Survival_Rate": len(survivors) / size * 100,
            "Average_Fitness": sum(fitness) / size, "Max_Fitness": max(fitness),
            "Min_Fitness": min(fitness), "Mutation_Count": len(mutations),
            "Mutation_Frequency": len(mutations) / size,
            "Beneficial_Mutations": impacts["Beneficial"], "Harmful_Mutations": impacts["Harmful"],
            "Neutral_Mutations": impacts["Neutral"],
            "Average_Length": sum(o.length for o in population) / size,
            "Average_GC": sum(o.gc for o in population) / size,
            "Rescued": rescued,
        }
        for kind in MUTATION_TYPES:
            record[f"Mutations_{kind}"] = types[kind]
        for species in all_species:
            members = [o for o in population if o.species == species]
            alive = sum(o.survived for o in members)
            record[f"Species_{species}_Population"] = len(members)
            record[f"Species_{species}_Survivors"] = alive
            record[f"Species_{species}_Survival_Rate"] = alive / len(members) * 100 if members else 0.0
        for name in ENVIRONMENTS:
            record[f"Env_{name}"] = environments[name]
        for name in INTERACTIONS:
            record[f"Interaction_{name}"] = interactions[name]
        record.update(diversity_metrics([organism.dna for organism in population]))
        return record
