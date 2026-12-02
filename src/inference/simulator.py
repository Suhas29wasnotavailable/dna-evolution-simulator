"""The simulator as a function from parameters to summary statistics, and the prior over parameters.

Inference treats three of the simulator's settings as unknown -- the quantities a biologist would
most want to read off an observed population, and the ones the project's own experiments vary:

=====================  ===========================  ==============================================
parameter              prior                        why this range
=====================  ===========================  ==============================================
``mutation_rate``      log-uniform 0.005 .. 0.2     per-base rate per generation; two orders of
                                                    magnitude around the default 0.05
``fitness_threshold``  uniform 45 .. 65             the survival cut-off, centred on the
                                                    project's 55
``noise_sd``           uniform 2 .. 10              phenotypic noise; the default 5.6 is the
                                                    dataset's regression residual
=====================  ===========================  ==============================================

An *observation* is a 30-generation run summarised by the statistics in ``SUMMARY_NAMES`` -- what a
field study of a real population could plausibly measure: how many survive, how fit they are, how
fast they mutate and what the mutations do, how the genome's composition drifts. Nothing in an
observation reveals the parameters directly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from config import DATASET_PATH, SimulationConfig
from src.simulation.evolution_engine import EvolutionEngine
from src.utils.data_loader import load_dataset

PARAM_NAMES = ("mutation_rate", "fitness_threshold", "noise_sd")
GENERATIONS = 30


@dataclass(frozen=True)
class Prior:
    """Independent priors on the three parameters, with an unbounded working parameterisation."""

    log_rate: tuple[float, float] = (math.log(0.005), math.log(0.2))
    threshold: tuple[float, float] = (45.0, 65.0)
    noise: tuple[float, float] = (2.0, 10.0)

    @property
    def bounds(self) -> np.ndarray:
        """Bounds in the working space (log mutation rate, threshold, noise)."""
        return np.array([self.log_rate, self.threshold, self.noise])

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draws in the working space; uniform there means log-uniform in the mutation rate."""
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        return lo + (hi - lo) * rng.random((n, 3))

    @staticmethod
    def to_params(z: np.ndarray) -> dict[str, float]:
        return {"mutation_rate": float(np.exp(z[0])), "fitness_threshold": float(z[1]),
                "noise_sd": float(z[2])}


SUMMARY_NAMES = (
    "survival_g1", "survival_early", "survival_late",
    "fitness_g1", "fitness_early", "fitness_late", "fitness_sd",
    "mutations_per_organism", "beneficial_share", "harmful_share",
    "gc_late", "length_late", "length_sd", "rescued",
)


@lru_cache(maxsize=1)
def _dataset():
    return load_dataset(DATASET_PATH)


def simulate(z: np.ndarray, seed: int) -> np.ndarray:
    """Run one population under working-space parameters ``z`` and summarise it."""
    p = Prior.to_params(z)
    cfg = replace(SimulationConfig(), generations=GENERATIONS, record_history=False, seed=seed,
                  mutation_rate=p["mutation_rate"], fitness_threshold=p["fitness_threshold"],
                  phenotypic_noise_sd=p["noise_sd"])
    stats = EvolutionEngine(cfg, _dataset()).run().generation_stats
    return summarise(stats)


def summarise(stats) -> np.ndarray:
    n = len(stats)
    early, late = stats.iloc[: max(n // 3, 1)], stats.iloc[-max(n // 2, 1):]
    muts = stats["Mutation_Count"].sum()
    return np.array([
        stats["Survival_Rate"].iloc[0], early["Survival_Rate"].mean(), late["Survival_Rate"].mean(),
        stats["Average_Fitness"].iloc[0], early["Average_Fitness"].mean(),
        late["Average_Fitness"].mean(), stats["Average_Fitness"].std(ddof=0),
        stats["Mutation_Frequency"].mean(),
        stats["Beneficial_Mutations"].sum() / max(muts, 1),
        stats["Harmful_Mutations"].sum() / max(muts, 1),
        late["Average_GC"].mean(), late["Average_Length"].mean(),
        stats["Average_Length"].std(ddof=0), stats["Rescued"].sum() / len(stats),
    ], dtype=float)


def _work(args: tuple[np.ndarray, int]) -> np.ndarray:
    return simulate(*args)


def simulate_bank(n: int, seed: int, prior: Prior = Prior(), workers: int | None = None
                  ) -> tuple[np.ndarray, np.ndarray]:
    """``n`` (parameters, summaries) pairs from the prior predictive, in parallel."""
    from multiprocessing import get_context

    rng = np.random.default_rng(seed)
    z = prior.sample(n, rng)
    seeds = rng.integers(0, 2**31, n)
    with get_context("spawn").Pool(workers) as pool:
        x = pool.map(_work, list(zip(z, seeds.tolist())), chunksize=16)
    return z, np.asarray(x)
