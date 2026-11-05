"""Data model for one digital organism."""
from __future__ import annotations

from dataclasses import dataclass, field

from src.models.mutation import Mutation


def gc_content(sequence: str) -> float:
    """Fraction of bases that are G or C (0 for an empty sequence)."""
    if not sequence:
        return 0.0
    return (sequence.count("G") + sequence.count("C")) / len(sequence)


@dataclass(slots=True)
class Organism:
    organism_id: str
    species: str
    dna: str
    generation: int = 1
    parent_id: str | None = None
    second_parent_id: str | None = None

    environment: str = "Normal"
    interaction_type: str = "Isolation"
    partner_id: str | None = None

    inherited_mutations: int = 0  # carried from ancestors along the primary parent line
    mutations: list[Mutation] = field(default_factory=list)  # acquired this generation

    # Fitness breakdown: fitness = base + beneficial - harmful + interaction + environment
    base_fitness: float = 0.0
    beneficial_effect: float = 0.0
    harmful_effect: float = 0.0
    interaction_effect: float = 0.0
    environment_effect: float = 0.0
    fitness: float = 0.0

    survival_probability: float = 0.0
    survived: bool = False

    @property
    def length(self) -> int:
        return len(self.dna)

    @property
    def gc(self) -> float:
        return gc_content(self.dna)

    @property
    def mutation_count(self) -> int:
        return self.inherited_mutations + len(self.mutations)

    @property
    def critical_hit(self) -> bool:
        return any(m.critical_hit for m in self.mutations)

    @property
    def mutation_label(self) -> str:
        """Type of the latest mutation this generation, or "None"; mirrors Mutation_Type."""
        return self.mutations[-1].mutation_type if self.mutations else "None"

    def to_record(self) -> dict:
        return {
            "Organism_ID": self.organism_id, "Generation": self.generation,
            "Parent_ID": self.parent_id or "", "Second_Parent_ID": self.second_parent_id or "",
            "Species": self.species, "DNA_Sequence": self.dna, "Sequence_Length": self.length,
            "GC_Content": round(self.gc, 4), "Mutation_Type": self.mutation_label,
            "Mutation_Position": self.mutations[-1].position if self.mutations else 0,
            "New_Mutations": len(self.mutations), "Mutation_Count": self.mutation_count,
            "Critical_Region_Hit": int(self.critical_hit), "Environment": self.environment,
            "Interaction_Type": self.interaction_type,
            "Base_Fitness": round(self.base_fitness, 3),
            "Beneficial_Effect": round(self.beneficial_effect, 3),
            "Harmful_Effect": round(self.harmful_effect, 3),
            "Interaction_Effect": round(self.interaction_effect, 3),
            "Environment_Effect": round(self.environment_effect, 3),
            "Fitness_Score": round(self.fitness, 3),
            "Survival_Probability": round(self.survival_probability, 4),
            "Survival_Status": int(self.survived),
        }
