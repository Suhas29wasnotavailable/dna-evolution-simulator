"""Loading the supplied spreadsheet without altering it."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.validators import validate_columns


def load_dataset(path: Path) -> pd.DataFrame:
    """Read the workbook, keeping the literal "None" label in Mutation_Type.

    pandas converts the text "None" to NaN by default, which would make 51 valid records
    look like missing data, so default NA parsing is switched off.
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    frame = pd.read_excel(path, keep_default_na=False, na_values=[""])
    missing = validate_columns(frame)
    if missing:
        raise ValueError(f"Dataset is missing columns: {', '.join(missing)}")
    return frame


def build_processed_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with derived columns and consistency flags; the source stays untouched."""
    processed = frame.copy()
    sequence = processed["DNA_Sequence"]
    processed["GC_Computed"] = (sequence.str.count("[GC]") / sequence.str.len()).round(4)
    processed["Sequence_Length"] = sequence.str.len()
    processed["Has_Recorded_Mutation"] = (processed["Mutation_Type"] != "None").astype(int)
    processed["Flag_Count_Type_Conflict"] = (
        (processed["Mutation_Type"] == "None") != (processed["Mutation_Count"] == 0)
    ).astype(int)
    for base in "ATGC":
        processed[f"Frac_{base}"] = (sequence.str.count(base) / sequence.str.len()).round(4)
    processed["Longest_Homopolymer"] = sequence.map(longest_run)
    return processed


def longest_run(sequence: str) -> int:
    best = run = 0
    previous = ""
    for base in sequence:
        run = run + 1 if base == previous else 1
        best = max(best, run)
        previous = base
    return best
