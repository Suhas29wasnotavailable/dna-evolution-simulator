"""Cross-sectional analysis of the 200 supplied records (no generational history exists)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.analysis.statistical_analysis import association_report, survival_table
from src.utils.validators import validate_dataset

FACTORS = ["Mutation_Type", "Critical_Region_Hit", "Environment", "Interaction_Type", "Species"]


@dataclass
class DatasetAnalysis:
    summary: dict
    validation: dict
    tables: dict[str, pd.DataFrame]
    associations: pd.DataFrame
    effects: pd.Series
    effects_r2: float
    gc_slopes: pd.Series
    presentation_check: pd.DataFrame


def estimate_effects(frame: pd.DataFrame) -> tuple[pd.Series, float, float, pd.Series]:
    """OLS effect sizes behind the [dataset] values in config.py.

    Reference levels: Species A, no mutation, Normal environment, Isolation.
    """
    dummies = pd.get_dummies(frame[["Species", "Mutation_Type", "Environment", "Interaction_Type"]]).astype(float)
    dummies = dummies.drop(columns=["Species_A", "Mutation_Type_None", "Environment_Normal", "Interaction_Type_Isolation"])
    dummies["Critical_Region_Hit"] = frame["Critical_Region_Hit"].astype(float)
    dummies["Mutation_Count"] = frame["Mutation_Count"].astype(float)
    dummies["GC_Content"] = frame["GC_Content"]
    model = LinearRegression().fit(dummies, frame["Fitness_Score"])
    residual_sd = float((frame["Fitness_Score"] - model.predict(dummies)).std())
    slopes = pd.Series({
        name: float(np.polyfit(group["GC_Content"], group["Fitness_Score"], 1)[0])
        for name, group in frame.groupby("Environment")
    })
    effects = pd.Series(model.coef_, index=dummies.columns).round(2)
    return effects, float(model.score(dummies, frame["Fitness_Score"])), residual_sd, slopes.round(1)


def _rate(frame: pd.DataFrame, mask: pd.Series) -> float:
    return float(frame.loc[mask, "Survival_Status"].mean() * 100)


def check_presentation(frame: pd.DataFrame) -> pd.DataFrame:
    """Recompute each headline number from the Phase 2 slides against the raw data."""
    critical = frame["Critical_Region_Hit"]
    interaction = frame["Interaction_Type"]
    environment = frame["Environment"]
    mutation = frame["Mutation_Type"]
    claims = [
        ("Overall survival %", 31.5, frame["Survival_Status"].mean() * 100),
        ("Cooperation survival %", 62, _rate(frame, interaction == "Cooperation")),
        ("Competition survival %", 10, _rate(frame, interaction == "Competition")),
        ("Critical region not hit survival %", 54, _rate(frame, critical == 0)),
        ("Critical region hit survival %", 12, _rate(frame, critical == 1)),
        ("Cold survival %", 46, _rate(frame, environment == "Cold")),
        ("Hot survival %", 18, _rate(frame, environment == "Hot")),
        ("Substitution survival %", 32, _rate(frame, mutation == "Substitution")),
        ("Insertion survival %", 20, _rate(frame, mutation == "Insertion")),
        ("Deletion survival %", 19, _rate(frame, mutation == "Deletion")),
        ("Mean fitness, no critical hit", 55.2, frame.loc[critical == 0, "Fitness_Score"].mean()),
        ("Mean fitness, critical hit", 41.4, frame.loc[critical == 1, "Fitness_Score"].mean()),
        ("Fitness-survival correlation r", 0.77, frame["Fitness_Score"].corr(frame["Survival_Status"])),
    ]
    table = pd.DataFrame(claims, columns=["Claim", "Slide", "Computed"])
    table["Computed"] = table["Computed"].round(2)
    table["Match"] = (table["Slide"] - table["Computed"]).abs() <= 0.5
    return table


def analyze_dataset(frame: pd.DataFrame, threshold: float = 55.0) -> DatasetAnalysis:
    effects, r2, residual_sd, slopes = estimate_effects(frame)
    summary = {
        "organisms": len(frame), "species": frame["Species"].nunique(),
        "recorded_mutations": int((frame["Mutation_Type"] != "None").sum()),
        "no_recorded_mutation": int((frame["Mutation_Type"] == "None").sum()),
        "survivors": int(frame["Survival_Status"].sum()),
        "survival_pct": float(frame["Survival_Status"].mean() * 100),
        "mean_fitness": float(frame["Fitness_Score"].mean()),
        "fitness_min": int(frame["Fitness_Score"].min()),
        "fitness_max": int(frame["Fitness_Score"].max()),
        "mean_gc": float(frame["GC_Content"].mean()),
        "residual_sd": residual_sd,
    }
    return DatasetAnalysis(
        summary=summary, validation=validate_dataset(frame, threshold),
        tables={column: survival_table(frame, column) for column in FACTORS},
        associations=association_report(frame, FACTORS), effects=effects, effects_r2=r2,
        gc_slopes=slopes, presentation_check=check_presentation(frame),
    )
