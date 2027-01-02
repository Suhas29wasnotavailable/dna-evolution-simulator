"""Command-line entry point for the DNA evolution simulation."""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

from config import (DATASET_PATH, ENVIRONMENTS, EXPERIMENT_GENERATIONS, EXPERIMENT_REPLICATES,
                    OUTPUT_DIR, SimulationConfig)
from src.analysis.dataset_analysis import analyze_dataset
from src.analysis.experiment_runner import run_experiments, summarize_experiments
from src.analysis.ml_prediction import run_ml_analysis
from src.analysis.statistical_analysis import interpret, summarize_simulation
from src.simulation.evolution_engine import EvolutionEngine, SimulationResult
from src.utils import reporting
from src.utils.data_loader import build_processed_dataset, load_dataset
from src.utils.reporting import console
from src.visualization import plot_generator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulating DNA Evolution to Analyze Mutation Impact and Survival Dynamics")
    parser.add_argument("--population", type=int, help="population size (default 200)")
    parser.add_argument("--generations", type=int, help="generations to simulate (default 50)")
    parser.add_argument("--mutation-rate", type=float, help="per-base mutation probability (default 0.05)")
    parser.add_argument("--seed", type=int, help="random seed (default 42)")
    parser.add_argument("--sequence-length", type=int, help="DNA length; values other than 12 use synthetic founders")
    parser.add_argument("--species", type=int, help="number of species; values other than 2 use synthetic founders")
    parser.add_argument("--threshold", type=float, help="fitness cutoff (default 55)")
    parser.add_argument("--selection", choices=["threshold", "proportionate"], help="selection strategy")
    parser.add_argument("--environment", choices=["mixed", "cycling", *ENVIRONMENTS], help="environment mode")
    parser.add_argument("--synthetic-founders", action="store_true", help="generate founders instead of using the dataset")
    parser.add_argument("--allow-extinction", action="store_true", help="disable the anti-collapse rescue")
    parser.add_argument("--replicates", type=int, default=EXPERIMENT_REPLICATES, help="paired seeds per experiment scenario")
    parser.add_argument("--analyze-dataset", action="store_true", help="run dataset analysis only")
    parser.add_argument("--ml-analysis", action="store_true", help="run machine learning analysis only")
    parser.add_argument("--experiments", action="store_true", help="run controlled experiments only")
    parser.add_argument("--sbi", action="store_true",
                        help="simulation-based inference: recover the simulator's parameters from "
                             "what a population did (about 10 minutes)")
    parser.add_argument("--sbi-simulations", type=int, default=20_000,
                        help="training simulations for --sbi (default 20000)")
    parser.add_argument("--quiet", action="store_true", help="hide generation-by-generation output")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH, help="path to the dataset workbook")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR, help="output directory")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> SimulationConfig:
    overrides = {
        "population_size": args.population, "generations": args.generations,
        "mutation_rate": args.mutation_rate, "seed": args.seed,
        "sequence_length": args.sequence_length, "num_species": args.species,
        "fitness_threshold": args.threshold, "selection_strategy": args.selection,
        "environment_mode": args.environment,
    }
    config = replace(SimulationConfig(), **{k: v for k, v in overrides.items() if v is not None})
    config = replace(config, use_dataset_founders=not args.synthetic_founders,
                     allow_extinction=args.allow_extinction)
    if config.population_size < 2 or config.generations < 1 or not 0 <= config.mutation_rate <= 1:
        raise ValueError("Need population >= 2, generations >= 1 and a mutation rate between 0 and 1")
    if not config.min_sequence_length <= config.sequence_length <= config.max_sequence_length:
        raise ValueError(f"Sequence length must be between {config.min_sequence_length} and "
                         f"{config.max_sequence_length}")
    # Fitness is clamped to [min_fitness, max_fitness]. A threshold above the maximum passes no one,
    # so every generation was refilled by the extinction rescue and the report described the rescue.
    low, high = config.fitness.min_fitness, config.fitness.max_fitness
    if not low <= config.fitness_threshold <= high:  # also used to score survival in the reports
        raise ValueError(f"Fitness threshold must be between {low:g} and {high:g}")
    return config


def simulation_requested(args: argparse.Namespace) -> bool:
    return any(value is not None for value in (
        args.population, args.generations, args.mutation_rate, args.seed, args.sequence_length,
        args.species, args.threshold, args.selection, args.environment)) or args.synthetic_founders


def dataset_stage(frame, config, paths) -> object:
    reporting.section("DATASET ANALYSIS (200 supplied records, cross-sectional)")
    analysis = analyze_dataset(frame, config.fitness_threshold)
    reporting.show_dataset(analysis)
    reporting.write_dataset_report(analysis, paths["reports"] / "dataset_validation.txt")
    build_processed_dataset(frame).to_csv(paths["datasets"] / "processed_dataset.csv", index=False)
    return analysis


def simulation_stage(frame, config, paths, analysis, quiet: bool) -> SimulationResult:
    reporting.section("DNA EVOLUTION SIMULATION")
    reporting.show_config(config)
    result = EvolutionEngine(config, frame).run(None if quiet else reporting.show_generation)
    if result.collapsed_at is not None:
        console.print(f"[red]Population collapsed at generation {result.collapsed_at}.[/]")
    data = paths["datasets"]
    result.initial_population.to_csv(data / "initial_population.csv", index=False)
    result.final_population.to_csv(data / "final_population.csv", index=False)
    result.organism_history.to_csv(data / "organism_history.csv", index=False)
    result.mutation_history.to_csv(data / "mutation_history.csv", index=False)
    result.generation_stats.to_csv(data / "generation_statistics.csv", index=False)

    summary = summarize_simulation(result)
    findings = interpret(summary, analysis.summary["survival_pct"], analysis.summary["mean_fitness"])
    reporting.write_simulation_report(summary, findings, config, paths["reports"] / "simulation_summary.txt")
    plot_generator.generate_simulation_plots(result, frame, config.fitness_threshold, paths["plots"])
    result.summary, result.findings = summary, findings
    return result


def ml_stage(frame, config, paths, history=None) -> None:
    reporting.section("MACHINE LEARNING: SURVIVAL PREDICTION")
    ml_result = run_ml_analysis(frame, config.seed, history)
    reporting.show_ml(ml_result)
    reporting.write_ml_report(ml_result, paths["reports"] / "machine_learning_report.txt")
    plot_generator.plot_ml_comparison(ml_result, paths["plots"])


def experiment_stage(frame, config, paths, replicates: int) -> None:
    reporting.section(f"CONTROLLED EXPERIMENTS ({replicates} paired seeds per scenario)")
    with console.status("Running experiments...") as status:
        results = run_experiments(config, frame, replicates, progress=lambda name: status.update(f"Running {name}"))
    results.to_csv(paths["datasets"] / "experiment_results.csv", index=False)
    summary = summarize_experiments(results)
    summary.to_csv(paths["datasets"] / "experiment_summary.csv", index=False)
    reporting.show_experiments(summary)
    reporting.write_experiment_report(summary, replicates, EXPERIMENT_GENERATIONS, paths["reports"] / "experiment_analysis.txt")
    plot_generator.plot_experiments(summary, paths["plots"])


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    try:
        config = build_config(args)
        frame = load_dataset(args.dataset)
    except (OSError, ValueError) as error:
        console.print(f"[red]Error:[/] {error}")
        return 1
    paths = {name: args.output / name for name in ("datasets", "plots", "reports")}
    for directory in paths.values():
        directory.mkdir(parents=True, exist_ok=True)

    reporting.show_banner()
    if args.sbi:
        from src.inference.run import main as sbi_main
        sbi_main(n_train=args.sbi_simulations)
        console.print(f"\n[green]Done[/] in {time.perf_counter() - started:.1f}s.")
        return 0
    selected = args.analyze_dataset or args.ml_analysis or args.experiments
    full_pipeline = not selected and not simulation_requested(args)

    analysis = None
    if full_pipeline or args.analyze_dataset or not selected:
        analysis = dataset_stage(frame, config, paths)
    result = None
    if not selected:
        result = simulation_stage(frame, config, paths, analysis, args.quiet)
    if full_pipeline or args.ml_analysis:
        ml_stage(frame, config, paths, result.organism_history if result else None)
    if full_pipeline or args.experiments:
        experiment_stage(frame, config, paths, args.replicates)
    if result:
        reporting.section("RESULTS")
        reporting.show_sample_mutations(result.mutation_history)
        reporting.show_final_summary(result.summary, result.findings)
    console.print(f"\n[green]Done[/] in {time.perf_counter() - started:.1f}s. Outputs in [bold]{args.output}[/]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
