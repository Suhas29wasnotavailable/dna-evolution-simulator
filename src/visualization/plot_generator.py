"""Static PNG charts built only from computed results."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import ENVIRONMENTS, INTERACTIONS, MUTATION_TYPES

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
MAGENTA, GREEN, VIOLET, RED = "#e87ba4", "#008300", "#6250d6", "#e34948"
GREY, INK, INK_SOFT, SURFACE = "#8a8984", "#0b0b0b", "#52514e", "#fcfcfb"
SERIES_ORDER = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
IMPACT_COLORS = {"Beneficial": BLUE, "Harmful": ORANGE, "Neutral": AQUA}
DATASET_LABEL, SIM_LABEL = "Supplied dataset", "Simulation (generation 1, before adaptation)"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": "#d6d5cf", "axes.labelcolor": INK_SOFT, "text.color": INK,
    "xtick.color": INK_SOFT, "ytick.color": INK_SOFT, "axes.titleweight": "bold",
    "axes.titlesize": 13, "axes.titlelocation": "left", "axes.grid": True, "grid.color": "#ecebe6",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "legend.frameon": False, "font.size": 10.5, "figure.dpi": 100,
})


def _save(figure: plt.Figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def _lines(frame: pd.DataFrame, series: dict[str, tuple[str, str]], title: str, ylabel: str,
           path: Path, threshold: float | None = None) -> None:
    figure, axis = plt.subplots(figsize=(9, 4.8))
    for label, (column, color) in series.items():
        axis.plot(frame["Generation"], frame[column], color=color, label=label)
    if threshold is not None:
        axis.axhline(threshold, color=GREY, linestyle="--", linewidth=1.5, label=f"Selection cutoff ({threshold:g})")
    axis.set(title=title, xlabel="Generation", ylabel=ylabel)
    if len(series) > 1 or threshold is not None:
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=len(series) + 1)
    _save(figure, path)


def _grouped_bars(table: pd.DataFrame, colors: list[str], title: str, xlabel: str, ylabel: str,
                  path: Path, labels: bool = True) -> None:
    figure, axis = plt.subplots(figsize=(9, 4.8))
    width = 0.8 / len(table.columns)
    positions = np.arange(len(table))
    for index, column in enumerate(table.columns):
        bars = axis.bar(positions + index * width - 0.4 + width / 2, table[column], width,
                        color=colors[index], edgecolor=SURFACE, linewidth=2, label=column)
        if labels:
            axis.bar_label(bars, fmt="%.0f", padding=2, fontsize=9, color=INK_SOFT)
    axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
    axis.set_xticks(positions, table.index)
    axis.grid(axis="x", visible=False)
    if len(table.columns) > 1:
        axis.legend()
    _save(figure, path)


def _dataset_vs_sim(dataset: pd.DataFrame, early: pd.DataFrame, column: str, order: list) -> pd.DataFrame:
    return pd.DataFrame({
        DATASET_LABEL: dataset.groupby(column)["Survival_Status"].mean().reindex(order) * 100,
        SIM_LABEL: early.groupby(column)["Survival_Status"].mean().reindex(order) * 100,
    })


def generate_simulation_plots(result, dataset: pd.DataFrame, threshold: float, directory: Path) -> list[Path]:
    stats = result.generation_stats
    history = result.organism_history
    mutations = result.mutation_history
    first_generation = history[history["Generation"] == 1]

    _lines(stats, {"Maximum fitness": ("Max_Fitness", BLUE), "Average fitness": ("Average_Fitness", ORANGE),
                   "Minimum fitness": ("Min_Fitness", AQUA)},
           "Population fitness across generations", "Fitness score (0-100)", directory / "fitness_trends.png", threshold)
    _lines(stats, {"Survival rate": ("Survival_Rate", BLUE)}, "Population survival across generations",
           "Survivors (% of population)", directory / "survival_trends.png")
    species = {f"Species {c.split('_')[1]}": (c, SERIES_ORDER[i]) for i, c in enumerate(
        c for c in stats if c.startswith("Species_") and c.endswith("_Population"))}
    _lines(stats, species, "Species population across generations", "Organisms", directory / "species_population.png")

    counts = pd.crosstab(mutations["mutation_type"], mutations["impact"]).reindex(
        index=list(MUTATION_TYPES), columns=list(IMPACT_COLORS), fill_value=0)
    _grouped_bars(counts, list(IMPACT_COLORS.values()), "Mutation events by type and impact",
                  "Mutation type", "Events (all generations)", directory / "mutation_distribution.png")

    impact = mutations.assign(Region=mutations["critical_hit"].map({True: "Critical region", False: "Non-critical region"}))
    table = impact.pivot_table(index="mutation_type", columns="Region", values="fitness_delta", aggfunc="mean")
    table = table.reindex(index=list(MUTATION_TYPES), columns=["Critical region", "Non-critical region"])
    figure, axis = plt.subplots(figsize=(9, 4.8))
    width, positions = 0.38, np.arange(3)
    for index, column in enumerate(table.columns):
        bars = axis.bar(positions + (index - 0.5) * width, table[column], width, color=SERIES_ORDER[index],
                        edgecolor=SURFACE, linewidth=2, label=column)
        axis.bar_label(bars, fmt="%.1f", padding=2, fontsize=9, color=INK_SOFT)
    axis.axhline(0, color=INK_SOFT, linewidth=1)
    axis.set(title="Mean fitness change per mutation", xlabel="Mutation type", ylabel="Fitness change (points)")
    axis.set_xticks(positions, table.index)
    axis.grid(axis="x", visible=False)
    axis.margins(y=0.15)
    axis.legend()
    _save(figure, directory / "mutation_fitness_impact.png")

    limit = result.config.sequence_length + 4
    heat = pd.crosstab(mutations["mutation_type"], mutations["position"].clip(upper=limit)).reindex(
        index=list(MUTATION_TYPES), columns=range(1, limit + 1), fill_value=0)
    figure, axis = plt.subplots(figsize=(9.5, 3.8))
    image = axis.imshow(heat.values, aspect="auto", cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "blues", ["#eef4fc", "#86b6ef", "#2a78d6", "#0d366b"]))
    axis.set_xticks(range(limit), [str(p) if p < limit else f"{p}+" for p in heat.columns])
    axis.set_yticks(range(3), heat.index)
    axis.grid(False)
    maximum = heat.values.max()
    for (row, column), value in np.ndenumerate(heat.values):
        axis.text(column, row, value, ha="center", va="center", fontsize=8.5,
                  color="white" if value > maximum * 0.55 else INK)
    axis.set(title="Mutation position heatmap", xlabel="Position in sequence (1-based)", ylabel="Mutation type")
    figure.colorbar(image, ax=axis, label="Events")
    _save(figure, directory / "mutation_heatmap.png")

    _grouped_bars(_dataset_vs_sim(dataset, first_generation, "Environment", list(ENVIRONMENTS)), [BLUE, ORANGE],
                  "Survival by environment", "Environment", "Survival rate (%)", directory / "environmental_analysis.png")
    _grouped_bars(_dataset_vs_sim(dataset, first_generation, "Interaction_Type", list(INTERACTIONS)), [BLUE, ORANGE],
                  "Survival by interaction type", "Interaction type", "Survival rate (%)", directory / "interaction_analysis.png")

    first, last = stats["Generation"].iloc[0], stats["Generation"].iloc[-1]
    figure, axis = plt.subplots(figsize=(9, 4.8))
    bins = np.linspace(0, 1, 14)
    axis.hist(history.loc[history["Generation"] == first, "GC_Content"], bins, histtype="step", linewidth=2,
              color=BLUE, label=f"Generation {first}")
    axis.hist(history.loc[history["Generation"] == last, "GC_Content"], bins, histtype="step", linewidth=2,
              color=ORANGE, label=f"Generation {last}")
    axis.set(title="GC content distribution, first vs last generation", xlabel="GC content (fraction of bases)", ylabel="Organisms")
    axis.legend()
    _save(figure, directory / "gc_content_analysis.png")

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(stats["Generation"], stats["Genetic_Diversity"], color=BLUE)
    axes[0].set(title="Positional entropy", xlabel="Generation", ylabel="Bits per position (max 2)", ylim=(0, 2))
    axes[1].plot(stats["Generation"], stats["Unique_Genotype_Fraction"] * 100, color=BLUE)
    axes[1].set(title="Unique genotypes", xlabel="Generation", ylabel="Share of population (%)", ylim=(0, 105))
    figure.suptitle("Genetic diversity across generations", fontweight="bold", x=0.01, ha="left")
    _save(figure, directory / "genetic_diversity.png")

    frames = []
    for name, data in ((DATASET_LABEL, dataset), (SIM_LABEL, first_generation)):
        rates = data.groupby("Mutation_Type")["Survival_Status"].mean().reindex(["None", *MUTATION_TYPES]) * 100
        frames.append(rates.rename(name))
    _grouped_bars(pd.concat(frames, axis=1), [BLUE, ORANGE], "Survival probability by mutation profile",
                  "Mutation type", "Survival rate (%)", directory / "survival_probability.png")
    return sorted(directory.glob("*.png"))


def plot_ml_comparison(result, directory: Path) -> None:
    table = result.cv_table.sort_values("CV_ROC_AUC")
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    axes[0].barh(table["Model"], table["CV_ROC_AUC"], xerr=table["CV_ROC_AUC_SD"], color=BLUE,
                 edgecolor=SURFACE, linewidth=2, ecolor=INK_SOFT, capsize=3)
    axes[0].axvline(0.5, color=GREY, linestyle="--", linewidth=1.5, label="Chance")
    axes[0].set(title="Model comparison (nested CV)", xlabel="ROC-AUC", xlim=(0, 1))
    axes[0].legend(loc="lower right")
    axes[0].grid(axis="y", visible=False)
    axes[1].plot(result.roc_points["fpr"], result.roc_points["tpr"], color=BLUE, label=result.best_model)
    axes[1].plot([0, 1], [0, 1], color=GREY, linestyle="--", linewidth=1.5, label="Chance")
    axes[1].set(title="ROC curve, hold-out test", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].legend(loc="lower right")
    _save(figure, directory / "ml_model_comparison.png")


def plot_experiments(summary: pd.DataFrame, directory: Path) -> None:
    groups = [(name, group) for name, group in summary.groupby("Experiment", sort=False) if len(group) > 1]
    groups.insert(0, ("1-3. Mutation rate", summary[summary["Experiment"].str[0].isin(list("123"))]))
    groups = [item for item in groups if not item[0].startswith(("2.", "3."))]
    figure, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    axes = list(axes.flat)
    axes[-1].axis("off")
    for axis, (name, group) in zip(axes, groups):
        group = group.iloc[::-1]
        axis.barh(group["Scenario"], group["Final_Fitness"], xerr=group["Final_Fitness_SD"], color=BLUE,
                  edgecolor=SURFACE, linewidth=2, ecolor=INK_SOFT, capsize=3)
        axis.set(title=name, xlabel="Mean fitness, last 10 generations", xlim=(0, 100))
        axis.grid(axis="y", visible=False)
    figure.suptitle("Controlled experiments: final fitness by scenario (bars show SD across seeds)",
                    fontweight="bold", x=0.01, ha="left")
    _save(figure, directory / "experiment_comparison.png")
