"""Statistical tests shared by the dataset and simulation analyses."""
from __future__ import annotations

import pandas as pd
from scipy import stats


def survival_table(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Count, mean fitness and survival % per category, best survival first."""
    table = frame.groupby(column).agg(
        Count=("Survival_Status", "size"), Mean_Fitness=("Fitness_Score", "mean"),
        Survival_Pct=("Survival_Status", lambda s: s.mean() * 100),
    )
    return table.sort_values("Survival_Pct", ascending=False).round(2)


def chi_square_survival(frame: pd.DataFrame, column: str) -> dict:
    """Chi-square test of independence with Cramer's V as an effect size."""
    table = pd.crosstab(frame[column], frame["Survival_Status"])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return {"chi2": 0.0, "p": 1.0, "cramers_v": 0.0}
    chi2, p, _, _ = stats.chi2_contingency(table)
    return {"chi2": float(chi2), "p": float(p),
            "cramers_v": float((chi2 / table.values.sum() / (min(table.shape) - 1)) ** 0.5)}


def anova_fitness(frame: pd.DataFrame, column: str) -> dict:
    groups = [group["Fitness_Score"].values for _, group in frame.groupby(column)]
    if len(groups) < 2:
        return {"f": 0.0, "p": 1.0}
    f, p = stats.f_oneway(*groups)
    return {"f": float(f), "p": float(p)}


def association_report(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """One row per factor, strongest association with survival first."""
    rows = []
    for column in columns:
        chi = chi_square_survival(frame, column)
        anova = anova_fitness(frame, column)
        rows.append({"Factor": column, "Chi2": chi["chi2"], "Chi2_p": chi["p"],
                     "Cramers_V": chi["cramers_v"], "ANOVA_F": anova["f"], "ANOVA_p": anova["p"]})
    return pd.DataFrame(rows).sort_values("Cramers_V", ascending=False).reset_index(drop=True)


def mutation_impact_table(mutations: pd.DataFrame) -> pd.DataFrame:
    """Events, impact shares and mean fitness change per mutation type."""
    table = mutations.groupby("mutation_type").agg(
        Events=("impact", "size"), Mean_Delta=("fitness_delta", "mean"),
        Beneficial_Pct=("impact", lambda s: (s == "Beneficial").mean() * 100),
        Harmful_Pct=("impact", lambda s: (s == "Harmful").mean() * 100),
        Neutral_Pct=("impact", lambda s: (s == "Neutral").mean() * 100),
    )
    return table.round(2)


def summarize_simulation(result) -> dict:
    """Every number in the final report and interpretation comes from this function."""
    stats_frame = result.generation_stats
    history = result.organism_history
    mutations = result.mutation_history
    mutated = history[history["New_Mutations"] > 0]
    window = min(5, len(stats_frame))
    start_diversity = stats_frame["Genetic_Diversity"].head(window).mean()
    end_diversity = stats_frame["Genetic_Diversity"].tail(window).mean()
    change = (end_diversity - start_diversity) / start_diversity * 100 if start_diversity else 0.0
    species_columns = [c for c in stats_frame if c.startswith("Species_") and c.endswith("_Population")]
    final_species = {c.split("_")[1]: int(stats_frame[c].iloc[-1]) for c in species_columns}
    return {
        "generations": len(stats_frame),
        "initial_population": int(stats_frame["Population"].iloc[0]),
        "final_population": int(stats_frame["Population"].iloc[-1]),
        "overall_survival": float(stats_frame["Survivors"].sum() / stats_frame["Population"].sum() * 100),
        "first_survival": float(stats_frame["Survival_Rate"].iloc[0]),
        "tail_survival": float(stats_frame["Survival_Rate"].tail(window).mean()),
        "first_fitness": float(stats_frame["Average_Fitness"].iloc[0]),
        "tail_fitness": float(stats_frame["Average_Fitness"].tail(window).mean()),
        "best_mutation": survival_table(mutated, "Mutation_Type") if len(mutated) else pd.DataFrame(),
        "unmutated_survival": float(history.loc[history["New_Mutations"] == 0, "Survival_Status"].mean() * 100),
        "critical_survival": survival_table(mutated, "Critical_Region_Hit") if len(mutated) else pd.DataFrame(),
        "environments": survival_table(history, "Environment"),
        "interactions": survival_table(history, "Interaction_Type"),
        "final_species": final_species,
        "dominant_species": max(final_species, key=final_species.get),
        "diversity_start": float(start_diversity), "diversity_end": float(end_diversity),
        "diversity_change_pct": float(change),
        "impact": mutation_impact_table(mutations),
        "frameshift": mutations.groupby("frameshift")["fitness_delta"].mean().round(2),
        "total_mutations": len(mutations),
        "beneficial": int((mutations["impact"] == "Beneficial").sum()),
        "harmful": int((mutations["impact"] == "Harmful").sum()),
        "neutral": int((mutations["impact"] == "Neutral").sum()),
        "extinctions": result.extinction_events, "rescued": result.total_rescued,
        "associations": association_report(history, ["Mutation_Type", "Critical_Region_Hit",
                                                     "Environment", "Interaction_Type"]),
    }


def interpret(summary: dict, dataset_survival: float, dataset_fitness: float) -> list[str]:
    """Plain-language findings; each sentence is conditional on computed values."""
    lines = []
    gain = summary["tail_fitness"] - summary["first_fitness"]
    verb = "rose" if gain > 0 else "fell"
    lines.append(f"Mean fitness {verb} from {summary['first_fitness']:.1f} to {summary['tail_fitness']:.1f} "
                 f"({gain:+.1f}) while survival moved from {summary['first_survival']:.1f}% to "
                 f"{summary['tail_survival']:.1f}%.")
    lines.append(f"Generation 1 survival ({summary['first_survival']:.1f}%) compares with "
                 f"{dataset_survival:.1f}% in the supplied dataset; mean fitness "
                 f"{summary['first_fitness']:.1f} vs {dataset_fitness:.1f}.")
    total = summary["total_mutations"]
    if total:
        lines.append(f"Of {total} mutations, {summary['harmful'] / total * 100:.1f}% were harmful, "
                     f"{summary['beneficial'] / total * 100:.1f}% beneficial and "
                     f"{summary['neutral'] / total * 100:.1f}% neutral under the model's context rules.")
    else:
        lines.append("No mutations occurred, so any change came from selection on founder variation alone.")
    frameshift = summary["frameshift"]
    if True in frameshift.index and False in frameshift.index:
        relation = "more costly" if frameshift[True] < frameshift[False] else "no more costly"
        lines.append(f"Frameshift indels were {relation} than other mutations "
                     f"(mean change {frameshift[True]:+.2f} vs {frameshift[False]:+.2f}).")
    top = summary["associations"].iloc[0]
    lines.append(f"The factor most strongly associated with survival was {top['Factor']} "
                 f"(Cramer's V = {top['Cramers_V']:.2f}).")
    environments = summary["environments"]
    lines.append(f"{environments.index[0]} was the most favourable environment "
                 f"({environments['Survival_Pct'].iloc[0]:.1f}% survival) and {environments.index[-1]} "
                 f"the least ({environments['Survival_Pct'].iloc[-1]:.1f}%).")
    if summary["extinctions"]:
        events = ", ".join(f"species {e['Species']} at generation {e['Generation']}" for e in summary["extinctions"])
        lines.append(f"Extinction occurred: {events}.")
    else:
        lines.append("No species went extinct in this run.")
    trend = "fell" if summary["diversity_change_pct"] < -1 else "rose" if summary["diversity_change_pct"] > 1 else "stayed stable"
    lines.append(f"Genetic diversity {trend} ({summary['diversity_start']:.2f} to "
                 f"{summary['diversity_end']:.2f} bits per position).")
    return lines
