"""Terminal output (Rich) and the plain-text reports in output/reports."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from config import SimulationConfig

console = Console()
DISCLAIMER = ("Synthetic sequences and simplified, configurable fitness rules. Results describe "
              "this model only and are not biological predictions about real organisms.")


def show_banner() -> None:
    title = Text("SIMULATING DNA EVOLUTION\n", style="bold cyan", justify="center")
    title.append("Mutation Impact and Survival Dynamics\n", style="white")
    title.append("Minor Project · Department of Computer Science, MIT Bengaluru", style="dim")
    console.print(Panel(title, box=box.DOUBLE, border_style="cyan"))


def section(name: str) -> None:
    console.print()
    console.rule(f"[bold cyan]{name}")


def frame_table(frame: pd.DataFrame, title: str = "", index: bool = False) -> Table:
    data = frame.reset_index() if index else frame
    table = Table(title=title or None, box=box.SIMPLE_HEAVY, title_justify="left", title_style="bold")
    for column in data.columns:
        table.add_column(str(column).replace("_", " "))
    for row in data.itertuples(index=False):
        table.add_row(*[f"{value:.2f}" if isinstance(value, float) else str(value) for value in row])
    return table


def show_dataset(analysis) -> None:
    s = analysis.summary
    status = "[green]PASSED[/]" if analysis.validation["passed"] else "[red]FAILED[/]"
    logical = sum(1 for count in analysis.validation["logical"].values() if count)
    console.print(f"Organisms: [bold]{s['organisms']}[/]   Species: [bold]{s['species']}[/]   "
                  f"Recorded mutations: [bold]{s['recorded_mutations']}[/]   No recorded mutation: "
                  f"[bold]{s['no_recorded_mutation']}[/]")
    console.print(f"Survivors: [bold]{s['survivors']}[/] ({s['survival_pct']:.1f}%)   "
                  f"Mean fitness: [bold]{s['mean_fitness']:.2f}[/]   Validation: {status}   "
                  f"Logical warnings: [yellow]{logical} types[/]")
    for name, count in analysis.validation["logical"].items():
        if count:
            console.print(f"  [yellow]![/] {name}: {count}")
    console.print(frame_table(analysis.associations.round(4), "Association with survival"))
    matched = int(analysis.presentation_check["Match"].sum())
    console.print(f"Presentation headline numbers reproduced: [bold]{matched}/{len(analysis.presentation_check)}[/]")


def show_config(config: SimulationConfig) -> None:
    table = Table(box=box.SIMPLE, show_header=False)
    table.add_column(style="dim")
    table.add_column(style="bold")
    founders = "supplied dataset" if config.use_dataset_founders and config.sequence_length == 12 \
        and config.num_species == 2 else "synthetic"
    for key, value in (
        ("Population size", config.population_size), ("Generations", config.generations),
        ("Founders", founders), ("Sequence length", config.sequence_length),
        ("Mutation rate (per base)", config.mutation_rate),
        ("Selection", f"{config.selection_strategy} (cutoff {config.fitness_threshold:g})"),
        ("Environment mode", config.environment_mode), ("Random seed", config.seed),
    ):
        table.add_row(key, str(value))
    console.print(table)


def show_generation(record: dict) -> None:
    species = "  ".join(f"{k.split('_')[1]}:{v:>3}" for k, v in record.items()
                        if k.startswith("Species_") and k.endswith("_Population"))
    console.print(
        f"[bold cyan]GEN {record['Generation']:02d}[/]  Pop {record['Population']}  "
        f"Survivors {record['Survivors']:>3}  Rate {record['Survival_Rate']:5.1f}%  "
        f"Fitness {record['Average_Fitness']:5.1f}  "
        f"[green]Ben {record['Beneficial_Mutations']:>3}[/]  [red]Harm {record['Harmful_Mutations']:>3}[/]  "
        f"Neut {record['Neutral_Mutations']:>3}  {species}", highlight=False)


def show_sample_mutations(mutations: pd.DataFrame) -> None:
    if mutations.empty:
        return
    table = Table(title="Example mutations from this run", box=box.SIMPLE_HEAVY, title_justify="left")
    for column in ("Type", "Pos", "Before", "After", "Change", "Impact", "Critical"):
        table.add_column(column)
    samples = [mutations[(mutations["mutation_type"] == kind) & (mutations["impact"] == impact)].head(1)
               for kind, impact in (("Substitution", "Beneficial"), ("Substitution", "Harmful"),
                                    ("Substitution", "Neutral"), ("Insertion", "Harmful"),
                                    ("Deletion", "Harmful"))]
    colors = {"Beneficial": "green", "Harmful": "red", "Neutral": "white"}
    for row in pd.concat(samples).itertuples():
        table.add_row(row.mutation_type, str(row.position), row.original_sequence, row.modified_sequence,
                      f"{row.fitness_delta:+.1f}", f"[{colors[row.impact]}]{row.impact}[/]",
                      "yes" if row.critical_hit else "no")
    console.print(table)


def show_final_summary(summary: dict, findings: list[str]) -> None:
    best = summary["best_mutation"]
    table = Table(title="FINAL SIMULATION SUMMARY", box=box.HEAVY_HEAD, show_header=False,
                  title_style="bold cyan", title_justify="left")
    table.add_column(style="dim")
    table.add_column(style="bold")
    extinction = ", ".join(f"Species {e['Species']} (gen {e['Generation']})" for e in summary["extinctions"]) or "None"
    species = ", ".join(f"{name}: {count}" for name, count in summary["final_species"].items())
    rows = [
        ("Total generations simulated", summary["generations"]),
        ("Initial population", summary["initial_population"]),
        ("Final population", summary["final_population"]),
        ("Overall survival", f"{summary['overall_survival']:.1f}%"),
        ("Average fitness improvement", f"{summary['tail_fitness'] - summary['first_fitness']:+.2f} "
                                        f"({summary['first_fitness']:.1f} to {summary['tail_fitness']:.1f})"),
        ("Most successful mutation type", f"{best.index[0]} ({best['Survival_Pct'].iloc[0]:.1f}% survival)"
                                          if len(best) else "No mutations occurred"),
        ("Most favourable environment", f"{summary['environments'].index[0]} "
                                        f"({summary['environments']['Survival_Pct'].iloc[0]:.1f}%)"),
        ("Most successful interaction", f"{summary['interactions'].index[0]} "
                                        f"({summary['interactions']['Survival_Pct'].iloc[0]:.1f}%)"),
        ("Dominant species", f"{summary['dominant_species']} ({species})"),
        ("Genetic diversity trend", f"{summary['diversity_start']:.2f} to {summary['diversity_end']:.2f} bits "
                                    f"({summary['diversity_change_pct']:+.1f}%)"),
        ("Extinction events", extinction),
        ("Rescued organisms", summary["rescued"]),
    ]
    for name, value in rows:
        table.add_row(name, str(value))
    console.print(table)
    console.print(Panel("\n".join(f"• {line}" for line in findings), title="Interpretation",
                        border_style="cyan"))
    console.print(f"[dim]{DISCLAIMER}[/]")


def show_ml(result) -> None:
    console.print(frame_table(result.cv_table.round(3), "Nested cross-validation (training data)"))
    console.print(frame_table(result.test_table.round(3), f"Hold-out test ({result.test_size} organisms)"))
    b = result.class_balance
    console.print(f"Best model by CV ROC-AUC: [bold green]{result.best_model}[/]   "
                  f"Class balance: {b['survived']} survived / {b['not_survived']} not ({b['survived_pct']:.1f}%)")
    console.print(f"Leakage check: Fitness_Score alone gives accuracy "
                  f"[bold]{result.leakage['accuracy_fitness_only']:.3f}[/] with a split at "
                  f"{result.leakage['split_at']:.1f}, so it is excluded from the features.")
    if result.transfer:
        console.print(f"Sim-to-dataset test: trained on {result.transfer['train_rows']} simulated organisms, "
                      f"ROC-AUC on the 200 dataset records = [bold]{result.transfer['ROC_AUC']:.3f}[/]")


def show_experiments(summary: pd.DataFrame) -> None:
    columns = ["Scenario", "Final_Fitness", "Final_Fitness_SD", "Fitness_Gain", "Tail_Survival_Pct",
               "Final_Diversity", "Rescued", "Extinctions"]
    for experiment, group in summary.groupby("Experiment", sort=False):
        console.print(frame_table(group[columns].round(2), experiment))


def _write(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_dataset_report(analysis, path: Path) -> None:
    s = analysis.summary
    lines = ["DATASET VALIDATION REPORT", "=" * 60,
             "Source: Synthetic_DNA_Evolution_Dataset.xlsx (not modified). This is a cross-sectional",
             "dataset; it contains no generation or parent-offspring history.", "",
             f"Organisms: {s['organisms']}  Species: {s['species']}",
             f"Recorded mutation type: {s['recorded_mutations']}  None: {s['no_recorded_mutation']}",
             f"Survivors: {s['survivors']} ({s['survival_pct']:.1f}%)",
             f"Fitness: mean {s['mean_fitness']:.2f}, range {s['fitness_min']}-{s['fitness_max']}",
             f"Mean GC: {s['mean_gc']:.3f}", "",
             f"STRUCTURAL CHECKS: {'PASSED' if analysis.validation['passed'] else 'FAILED'}"]
    lines += [f"  {name}: {count}" for name, count in analysis.validation["hard"].items()]
    lines += ["", "LOGICAL CONSISTENCY (flagged, not corrected)"]
    lines += [f"  {name}: {count}" for name, count in analysis.validation["logical"].items()]
    lines += ["", "Survival_Status is a deterministic function of Fitness_Score when the last check is 0.",
              "", "SURVIVAL BY FACTOR"]
    for name, table in analysis.tables.items():
        lines += [f"\n{name}", table.to_string()]
    lines += ["", "ASSOCIATION TESTS", analysis.associations.round(4).to_string(index=False),
              "", f"OLS EFFECT ESTIMATES ON FITNESS (R2 = {analysis.effects_r2:.3f}, residual SD = {s['residual_sd']:.2f})",
              "Reference levels: Species A, no mutation, Normal, Isolation. Basis of [dataset] values in config.py.",
              analysis.effects.to_string(), "", "FITNESS-ON-GC SLOPE WITHIN EACH ENVIRONMENT",
              analysis.gc_slopes.to_string(), "", "PRESENTATION NUMBERS RECOMPUTED",
              analysis.presentation_check.to_string(index=False)]
    _write(path, lines)


def write_simulation_report(summary: dict, findings: list[str], config: SimulationConfig, path: Path) -> None:
    lines = ["SIMULATION SUMMARY", "=" * 60, DISCLAIMER, "",
             f"Population {config.population_size}, generations {config.generations}, mutation rate "
             f"{config.mutation_rate}, {config.selection_strategy} selection at {config.fitness_threshold:g}, "
             f"environment {config.environment_mode}, seed {config.seed}", "",
             f"Overall survival: {summary['overall_survival']:.2f}%",
             f"Fitness: {summary['first_fitness']:.2f} to {summary['tail_fitness']:.2f}",
             f"Dominant species: {summary['dominant_species']} {summary['final_species']}",
             f"Extinctions: {summary['extinctions'] or 'none'}",
             f"Rescued organisms: {summary['rescued']}", "", "INTERPRETATION"]
    lines += [f"- {line}" for line in findings]
    lines += ["", "MUTATION IMPACT (fitness change from sequence context)", summary["impact"].to_string(),
              "", "Mean fitness change, frameshift vs other", summary["frameshift"].to_string(),
              "", "SURVIVAL BY MUTATION TYPE (organisms mutated that generation)", summary["best_mutation"].to_string(),
              f"Organisms with no new mutation: {summary['unmutated_survival']:.2f}% survival",
              "", "SURVIVAL BY CRITICAL-REGION HIT", summary["critical_survival"].to_string(),
              "", "SURVIVAL BY ENVIRONMENT", summary["environments"].to_string(),
              "", "SURVIVAL BY INTERACTION", summary["interactions"].to_string(),
              "", "ASSOCIATION TESTS", summary["associations"].round(4).to_string(index=False),
              "Tests pool organisms across generations, so rows are not independent; treat p-values as descriptive."]
    _write(path, lines)


def explain_best_model(result) -> list[str]:
    """Reason from computed values; a tie within CV spread is reported as a tie."""
    models = result.cv_table[result.cv_table["Model"] != "Baseline (majority class)"]
    best, runner = models.iloc[0], models.iloc[1]
    gap = best["CV_ROC_AUC"] - runner["CV_ROC_AUC"]
    lines = [f"{best['Model']} had the highest CV ROC-AUC ({best['CV_ROC_AUC']:.3f}), {gap:.3f} ahead of "
             f"{runner['Model']} ({runner['CV_ROC_AUC']:.3f})."]
    if gap < best["CV_ROC_AUC_SD"]:
        lines.append(f"That gap is within one CV standard deviation ({best['CV_ROC_AUC_SD']:.3f}), "
                     "so the two are not distinguishable on this data.")
    lines.append(f"An additive model explains R2 = {result.additive_r2:.2f} of Fitness_Score, and survival is a "
                 "cutoff on that score, so most of the signal is linear in these features.")
    if best["Model"] == "Logistic Regression":
        lines.append("That favours a low-variance linear model on only 150 training records.")
    return lines


def write_ml_report(result, path: Path) -> None:
    b = result.class_balance
    lines = ["MACHINE LEARNING REPORT", "=" * 60,
             "Target: Survival_Status. Excluded: Organism_ID, Fitness_Score, generation and parent IDs.",
             f"Class balance: {b['survived']} survived, {b['not_survived']} not ({b['survived_pct']:.1f}% positive).",
             "Models use balanced class weights where supported; tuning is nested inside CV.", "",
             "NESTED CROSS-VALIDATION (training set)", result.cv_table.round(3).to_string(index=False), "",
             f"HOLD-OUT TEST ({result.test_size} organisms)", result.test_table.round(3).to_string(index=False), "",
             f"Selected by CV ROC-AUC, not test score: {result.best_model} {result.best_params}",
             f"Confusion matrix [[TN FP],[FN TP]]: {result.confusion.tolist()}", "",
             "WHY THIS MODEL", *explain_best_model(result), "",
             "PERMUTATION IMPORTANCE ON TEST SET (ROC-AUC drop)", result.importance.round(4).to_string(), "",
             "LEAKAGE INVESTIGATION",
             f"A one-split tree on Fitness_Score alone reaches accuracy {result.leakage['accuracy_fitness_only']:.3f}, "
             f"splitting at {result.leakage['split_at']:.1f}.",
             "Survival is therefore a deterministic rule on Fitness_Score, which is why it is excluded."]
    if result.transfer:
        t = result.transfer
        lines += ["", "SIMULATION-TO-DATASET TEST",
                  f"Trained on {t['train_rows']} organisms from simulated generations 1-5, tested on all 200 dataset records.",
                  f"Accuracy {t['Accuracy']:.3f}, F1 {t['F1']:.3f}, ROC-AUC {t['ROC_AUC']:.3f}.",
                  "Founders come from the dataset, so this is a consistency check, not independent validation."]
    lines += ["", "LIMITATIONS",
              "200 synthetic records give wide uncertainty; a hold-out of this size can shift several points by split.",
              "The result says nothing about real organisms and is not biologically validated."]
    _write(path, lines)


def write_experiment_report(summary: pd.DataFrame, replicates: int, generations: int, path: Path) -> None:
    lines = ["EXPERIMENT ANALYSIS", "=" * 60,
             f"{replicates} paired seeds per scenario, {generations} generations, 200 organisms, dataset founders.",
             "Scenarios in a replicate share founders and random streams. Tail metrics average the last 10 generations.",
             "Paired_p is an exploratory t-test against Baseline with no multiple-comparison correction.", ""]
    for experiment, group in summary.groupby("Experiment", sort=False):
        ranked = group.sort_values("Final_Fitness", ascending=False)
        lines += [experiment, "-" * 60, group.drop(columns="Experiment").round(3).to_string(index=False)]
        if len(group) > 1:
            lines.append(f"Highest final fitness: {ranked['Scenario'].iloc[0]} ({ranked['Final_Fitness'].iloc[0]:.2f}); "
                         f"lowest: {ranked['Scenario'].iloc[-1]} ({ranked['Final_Fitness'].iloc[-1]:.2f}).")
        lines.append("")
    _write(path, lines)
