"""Pairwise interactions plus ecosystem-level dominance and resource competition."""
from __future__ import annotations

import random
from collections import Counter, defaultdict

from config import INTERACTIONS, SimulationConfig
from src.models.organism import Organism


def _genetic(organism: Organism) -> float:
    return organism.base_fitness + organism.beneficial_effect - organism.harmful_effect


class InteractionEngine:
    def __init__(self, config: SimulationConfig, rng: random.Random) -> None:
        self.config = config
        self.rng = rng

    def apply(self, population: list[Organism]) -> None:
        """Assign categories and set each organism's interaction_effect."""
        self._assign_types(population)
        by_species: dict[str, list[Organism]] = defaultdict(list)
        for organism in population:
            organism.interaction_effect = 0.0
            organism.partner_id = None
            by_species[organism.species].append(organism)
        for organism in population:
            if organism.interaction_type == "Cooperation":
                self._cooperate(organism, by_species[organism.species])
            elif organism.interaction_type == "Competition":
                self._compete(organism, by_species[organism.species])
        self._symbiosis(population)
        self._dominance(population, by_species)
        self._resource_competition(population)

    def _assign_types(self, population: list[Organism]) -> None:
        cfg = self.config
        for organism in population:
            organism.interaction_type = cfg.forced_interaction or self.rng.choices(
                INTERACTIONS, [cfg.interaction.weights[name] for name in INTERACTIONS])[0]

    def _partner(self, organism: Organism, pool: list[Organism]) -> Organism | None:
        if len(pool) < 2:
            return None
        partner = self.rng.choice(pool)
        while partner is organism:
            partner = self.rng.choice(pool)
        return partner

    def _cooperate(self, organism: Organism, pool: list[Organism]) -> None:
        partner = self._partner(organism, pool)
        if partner is None:
            organism.interaction_type = "Isolation"
            return
        organism.partner_id = partner.organism_id
        organism.interaction_effect += self.config.interaction.cooperation_bonus

    def _compete(self, organism: Organism, pool: list[Organism]) -> None:
        partner = self._partner(organism, pool)
        if partner is None:
            organism.interaction_type = "Isolation"
            return
        organism.partner_id = partner.organism_id
        cfg = self.config.interaction
        won = _genetic(organism) >= _genetic(partner)
        organism.interaction_effect -= cfg.competition_winner_penalty if won else cfg.competition_loser_penalty

    def _symbiosis(self, population: list[Organism]) -> None:
        """Pair symbionts across species; both benefit. Unpaired organisms fall back to Isolation."""
        groups: dict[str, list[Organism]] = defaultdict(list)
        for organism in population:
            if organism.interaction_type == "Symbiosis":
                groups[organism.species].append(organism)
        for group in groups.values():
            self.rng.shuffle(group)
        lists = list(groups.values())
        while len(lists) >= 2:
            lists.sort(key=len, reverse=True)
            first, second = lists[0].pop(), lists[1].pop()
            first.partner_id, second.partner_id = second.organism_id, first.organism_id
            first.interaction_effect += self.config.interaction.symbiosis_bonus
            second.interaction_effect += self.config.interaction.symbiosis_bonus
            lists = [group for group in lists if group]
        for leftover in (lists[0] if lists else []):
            leftover.interaction_type = "Isolation"

    def _dominance(self, population: list[Organism], by_species: dict[str, list[Organism]]) -> None:
        """A majority species above the share limit suppresses the rest, scaled by its excess."""
        cfg = self.config.interaction
        leader, count = max(((s, len(g)) for s, g in by_species.items()), key=lambda item: item[1])
        share = count / len(population)
        if share <= cfg.dominance_share or len(by_species) < 2:
            return
        penalty = cfg.dominance_penalty * (share - cfg.dominance_share) / (1 - cfg.dominance_share)
        for organism in population:
            if organism.species != leader:
                organism.interaction_effect -= penalty

    def _resource_competition(self, population: list[Organism]) -> None:
        """In limited environments, cost grows with species overlap (1 at an even split)."""
        cfg = self.config.interaction
        local: dict[str, Counter] = defaultdict(Counter)
        for organism in population:
            if organism.environment in cfg.resource_limited_environments:
                local[organism.environment][organism.species] += 1
        for organism in population:
            counts = local.get(organism.environment)
            if not counts or len(counts) < 2:
                continue
            total = sum(counts.values())
            others = 1 - counts[organism.species] / total
            organism.interaction_effect -= cfg.resource_overlap_penalty * 2 * others
