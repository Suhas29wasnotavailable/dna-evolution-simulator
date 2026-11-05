"""Controlled experiments with common random numbers.

Every scenario in a replicate shares its seed, so founders and stage random streams match
and differences come from the changed parameter rather than from unrelated randomness.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import pandas as pd
from scipy import stats

from config import (ENVIRONMENTS, EXPERIMENT_GENERATIONS, EXPERIMENT_REPLICATES, INTERACTIONS,
                    MUTATION_TYPES, SimulationConfig)
from src.simulation.evolution_engine import EvolutionEngine, SimulationResult

TAIL = 10  # generations averaged for the end-of-run steady-state metrics
METRICS = ["Final_Fitness", "Fitness_Gain", "Tail_Survival_Pct", "Final_Diversity",
           "Fitness_Instability", "Harmful_Share_Pct", "Final_Length", "Rescued", "Extinctions"]


@dataclass(frozen=True)
class Scenario:
    experiment: str
    name: str
    overrides: dict = field(default_factory=dict)


def _base_overrides() -> dict:
    return {"environment_mode": "Normal"}


def build_scenarios() -> list[Scenario]:
    base = _base_overrides()
    scenarios = [
        Scenario("1. Baseline", "Baseline", base),
        Scenario("2. High mutation rate", "Rate 0.15", {**base, "mutation_rate": 0.15}),
        Scenario("3. Low mutation rate", "Rate 0.01", {**base, "mutation_rate": 0.01}),
    ]
    scenarios += [Scenario("4. Mutation types", f"{kind} only",
                           {**base, "mutation_type_weights": {kind: 1.0}}) for kind in MUTATION_TYPES]
    scenarios += [Scenario("5. Environmental pressure", env, {"environment_mode": env}) for env in ENVIRONMENTS]
    scenarios += [Scenario("6. Interaction effects", name, {**base, "forced_interaction": name})
                  for name in INTERACTIONS]
    scenarios += [Scenario("7. Selection pressure", f"Threshold {value}", {**base, "fitness_threshold": float(value)})
                  for value in (45, 50, 55, 60, 65)]
    scenarios.append(Scenario("7. Selection pressure", "Fitness-proportionate",
                              {**base, "selection_strategy": "proportionate"}))
    return scenarios


def _metrics(result: SimulationResult) -> dict:
    stats_frame = result.generation_stats
    tail = stats_frame.tail(TAIL)
    mutations = stats_frame["Mutation_Count"].sum()
    return {
        "Final_Fitness": tail["Average_Fitness"].mean(),
        "Fitness_Gain": tail["Average_Fitness"].mean() - stats_frame["Average_Fitness"].iloc[0],
        "Tail_Survival_Pct": tail["Survival_Rate"].mean(),
        "Final_Diversity": tail["Genetic_Diversity"].mean(),
        "Fitness_Instability": tail["Average_Fitness"].std(),
        "Harmful_Share_Pct": stats_frame["Harmful_Mutations"].sum() / mutations * 100 if mutations else 0.0,
        "Final_Length": tail["Average_Length"].mean(),
        "Rescued": result.total_rescued,
        "Extinctions": len(result.extinction_events),
    }


def run_experiments(base: SimulationConfig, dataset: pd.DataFrame, replicates: int = EXPERIMENT_REPLICATES,
                    generations: int = EXPERIMENT_GENERATIONS,
                    progress: Callable[[str], None] | None = None) -> pd.DataFrame:
    """Run every scenario across paired seeds; one output row per scenario and seed."""
    rows = []
    for scenario in build_scenarios():
        if progress:
            progress(f"{scenario.experiment}: {scenario.name}")
        for replicate in range(replicates):
            config = replace(base, generations=generations, seed=base.seed + replicate,
                             record_history=False, **scenario.overrides)
            result = EvolutionEngine(config, dataset).run()
            rows.append({"Experiment": scenario.experiment, "Scenario": scenario.name,
                         "Seed": config.seed, **_metrics(result)})
    return pd.DataFrame(rows)


def summarize_experiments(results: pd.DataFrame) -> pd.DataFrame:
    """Mean per scenario, plus the paired comparison against that experiment's reference."""
    order = results[["Experiment", "Scenario"]].drop_duplicates()
    summary = results.groupby(["Experiment", "Scenario"], sort=False)[METRICS].mean().reset_index()
    spread = results.groupby(["Experiment", "Scenario"], sort=False)["Final_Fitness"].std().values
    summary["Final_Fitness_SD"] = spread
    baseline = results[results["Scenario"] == "Baseline"].set_index("Seed")["Final_Fitness"]
    p_values = []
    for row in order.itertuples():
        scenario = results[results["Scenario"] == row.Scenario].set_index("Seed")["Final_Fitness"]
        if row.Scenario == "Baseline" or len(baseline) < 2 or (scenario - baseline).std() == 0:
            p_values.append(float("nan"))
        else:
            p_values.append(float(stats.ttest_rel(scenario.loc[baseline.index], baseline).pvalue))
    summary["Paired_p_vs_Baseline"] = p_values
    return summary
