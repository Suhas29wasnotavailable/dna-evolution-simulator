# Simulating DNA Evolution to Analyze Mutation Impact and Survival Dynamics

Terminal-based evolutionary simulation, statistical analysis and survival prediction.
Minor project, Department of Computer Science, MIT Bengaluru.

> **Scope.** Sequences are synthetic and every fitness rule is a simplified, configurable
> assumption. Results describe this model only. They are not biological predictions, and
> the ML results are not validated on real organisms.

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python main.py                     # full pipeline, about 45 seconds
python main.py --population 200 --generations 50 --mutation-rate 0.05 --seed 42
python main.py --analyze-dataset
python main.py --ml-analysis
python main.py --experiments
pytest tests/
```

Other options: `--threshold`, `--selection {threshold,proportionate}`,
`--environment {mixed,cycling,Cold,Normal,Hot,"High Competition","Resource Scarcity"}`,
`--sequence-length`, `--species`, `--synthetic-founders`, `--allow-extinction`,
`--replicates`, `--quiet`. See `python main.py --help`.

Passing only simulation parameters runs dataset validation and that simulation, without
the ML and experiment stages.

## Pipeline

Generation-1 founders are the 200 dataset organisms; each generation then runs:

```
Mutation -> Fitness (genetics) -> Environment + Interaction -> Selection -> Reproduction -> Analytics
```

| Path | Responsibility |
|---|---|
| `config.py` | Every scoring rule and parameter |
| `src/simulation/` | DNA generation, mutation, fitness, environment, interactions, selection, reproduction, main loop |
| `src/analysis/` | Dataset analysis, statistics, diversity, experiments, ML |
| `src/visualization/` | Static PNG charts |
| `src/utils/` | Loading, validation, terminal and text reports |
| `tests/` | Unit tests |

## Fitness model

`Fitness = Base + Beneficial - Harmful + Interaction + Environmental Adaptation`, clamped to 0-100.

- **Genetic score** is a pure function of the sequence: motif match across two critical
  regions, minus a length-drift cost.
- **Base** is the score of the sequence before this generation's mutations.
- **Beneficial / Harmful** are the summed positive / negative score changes each mutation
  actually caused. Base + Beneficial - Harmful therefore always equals the current genetic
  score, labels come from sequence context, and differences are heritable.
- **Frameshifts** are emergent: critical regions may be read at offsets of 0 or +/-3, so an
  out-of-frame indel loses downstream function and an in-frame one keeps it.
- **Environment** combines an offset, a GC-compatibility slope, a species response, and
  specific costs: extra bases under scarcity, weak genotypes under high competition.
- **Interaction** combines pair effects with ecosystem-level dominance and resource competition.

Survival is `fitness + noise >= 55`. The noise SD (5.6) is the dataset's regression residual,
so a beneficial mutation does not guarantee survival. Fitness-proportionate selection is the
alternative strategy.

## Design decisions

- **Literal `None`.** `Mutation_Type` holds the text "None", which pandas reads as NaN by
  default, so default NA parsing is off.
- **Calibration.** Values tagged `[dataset]` in `config.py` are regression estimates; the
  evidence is reprinted in `dataset_validation.txt`. Values tagged `[assumption]` are not
  determined by the data. Two deliberately depart from it because the specification asks:
  the symbiosis bonus (dataset shows almost no gain) and the scarcity penalty (dataset +0.7).
- **Critical regions** are not defined by the dataset (hits occur at every position), so
  their location is an assumption.
- **Non-overlapping generations** (Wright-Fisher style). Survivors found the next generation.
- **Variable-length crossover** cuts both parents at one valid index, within the same species.
  Pairs more than 3 bases apart in length are incompatible and the child is a clone.
- **Common random numbers.** Each stage has its own seeded stream, and scenarios in a replicate
  share seeds, so comparisons isolate the changed parameter.
- **ML excludes `Fitness_Score`** because survival is exactly `Fitness_Score >= 55`. Tuning is
  nested inside cross-validation, and the model is chosen by CV score, not test score.
- **Rescue** keeps the fittest 5% if selection would otherwise collapse the population. Every
  rescued organism is counted and reported; `--allow-extinction` disables it.

## Known dataset inconsistencies (flagged, not corrected)

Reported in full in `output/reports/dataset_validation.txt`:

- 41 records have `Mutation_Type = None` but `Mutation_Count > 0`; 19 typed records have a count of 0.
- 25 `None` records have `Critical_Region_Hit = 1`.
- All 102 indel records still have 12 bases, so indels did not change the stored sequence.
- The file holds no generation or parentage data, so it is used only as cross-sectional data
  and as founder genomes.

## Limitations

The genome is 12 bases, so the adaptive landscape saturates quickly. The GC effects reflect
patterns in synthetic data, not thermodynamics. Association tests pool organisms across
generations, which are related, so simulation p-values are descriptive.
