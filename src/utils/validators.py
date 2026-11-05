"""Validation rules for dataset records. Nothing here modifies the data."""
from __future__ import annotations

import re

import pandas as pd

from config import ENVIRONMENTS, EXPECTED_COLUMNS, INTERACTIONS, MUTATION_TYPES

DNA_PATTERN = re.compile(r"^[ATGC]+$")
GC_TOLERANCE = 0.006  # dataset GC is rounded to 2 decimals


def is_valid_dna(sequence: object) -> bool:
    return isinstance(sequence, str) and bool(DNA_PATTERN.match(sequence))


def validate_columns(frame: pd.DataFrame) -> list[str]:
    """Return expected columns that are missing."""
    return [column for column in EXPECTED_COLUMNS if column not in frame.columns]


def validate_dataset(frame: pd.DataFrame, threshold: float = 55.0) -> dict:
    """Run all structural and logical checks; each check reports a count of offenders."""
    computed_gc = frame["DNA_Sequence"].str.count("[GC]") / frame["DNA_Sequence"].str.len()
    no_type = frame["Mutation_Type"] == "None"
    indel = frame["Mutation_Type"].isin(["Insertion", "Deletion"])
    reference_length = int(frame["DNA_Sequence"].str.len().mode()[0])
    hard = {
        "Missing values": int(frame.drop(columns=[]).isna().sum().sum()),
        "Duplicate Organism_ID": int(frame["Organism_ID"].duplicated().sum()),
        "Invalid DNA sequences": int((~frame["DNA_Sequence"].map(is_valid_dna)).sum()),
        "GC_Content mismatch vs sequence": int(((computed_gc - frame["GC_Content"]).abs() > GC_TOLERANCE).sum()),
        "Unknown Mutation_Type": int((~frame["Mutation_Type"].isin((*MUTATION_TYPES, "None"))).sum()),
        "Unknown Environment": int((~frame["Environment"].isin(ENVIRONMENTS)).sum()),
        "Unknown Interaction_Type": int((~frame["Interaction_Type"].isin(INTERACTIONS)).sum()),
        "Survival_Status not 0/1": int((~frame["Survival_Status"].isin([0, 1])).sum()),
    }
    logical = {
        "Mutation_Type None but Mutation_Count > 0": int((no_type & (frame["Mutation_Count"] > 0)).sum()),
        "Mutation_Type None but Critical_Region_Hit = 1": int((no_type & (frame["Critical_Region_Hit"] == 1)).sum()),
        "Mutation_Type None but Mutation_Position set": int((no_type & (frame["Mutation_Position"] > 0)).sum()),
        "Typed mutation but Mutation_Count = 0": int((~no_type & (frame["Mutation_Count"] == 0)).sum()),
        "Indel record with unchanged reference length": int((indel & (frame["DNA_Sequence"].str.len() == reference_length)).sum()),
        "Survival disagrees with Fitness >= threshold": int((((frame["Fitness_Score"] >= threshold).astype(int)) != frame["Survival_Status"]).sum()),
    }
    return {"hard": hard, "logical": logical, "passed": not any(hard.values())}
