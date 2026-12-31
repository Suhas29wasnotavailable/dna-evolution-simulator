# Simulating DNA Evolution to Analyze Mutation Impact and Survival Dynamics

[![tests](https://github.com/Suhas29wasnotavailable/dna-evolution-simulator/actions/workflows/tests.yml/badge.svg)](https://github.com/Suhas29wasnotavailable/dna-evolution-simulator/actions/workflows/tests.yml)

Terminal-based evolutionary simulation, statistical analysis and survival prediction.
Minor project, Department of Computer Science, MIT Bengaluru.

**[▶ Run the simulation live](https://suhas29wasnotavailable.github.io/dna-evolution-simulator/)**: set the population, mutation rate, selection and environment, and watch fitness, survival and the two species compete across generations. The engine runs unchanged in your browser.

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
python main.py --sbi               # simulation-based inference (see below)
```

Other options: `--threshold`, `--selection {threshold,proportionate}`,
`--environment {mixed,cycling,Cold,Normal,Hot,"High Competition","Resource Scarcity"}`,
`--sequence-length`, `--species`, `--synthetic-founders`, `--allow-extinction`,
`--replicates`, `--quiet`. See `python main.py --help`.

Passing only simulation parameters runs dataset validation and that simulation, without
the ML and experiment stages.

## Simulation-based inference: reading the parameters back off a population

The simulator turns parameters into a population's history. Inference asks the reverse: **given
what a population did, which mutation rate, survival threshold and phenotypic noise produced it?**
There is no likelihood to write down for an agent-based simulator like this, which is exactly the
setting simulation-based inference exists for.

```bash
python main.py --sbi          # about 25 minutes the first time; the simulation bank is cached
```

20,000 simulated populations (30 generations, summarised by 14 statistics a field study could
measure) train each method. Each is then scored on 300 *held-out* populations whose true parameters
it never saw ([`output/reports/sbi_report.txt`](output/reports/sbi_report.txt)):

| Method | Error: mutation rate / threshold / noise | 90% interval width | 90% interval coverage | Per observation |
|---|---|---|---|---|
| Rejection ABC, nearest 0.2% | 0.027 / 0.028 / 0.200 | 0.17 / 0.24 / 0.84 | 97% / 98% / 91% | 2 ms |
| Neural ratio estimation (NRE) | 0.013 / 0.020 / 0.155 | 0.06 / 0.08 / 0.56 | 92% / 86% / 86% | 25 ms |
| **NRE, ensemble of 5** | **0.010 / 0.018 / 0.140** | 0.07 / 0.09 / 0.63 | **98% / 94% / 93%** | 141 ms |

<sub>Errors and widths are shares of the prior range (a posterior equal to the prior scores about
0.25 and 0.90). Coverage should be at least the nominal 90%.</sub>

- **Amortised neural inference is far sharper than ABC.** Neural ratio estimation (Hermans et al.,
  2020) trains a classifier to tell matched (parameters, data) pairs from shuffled ones, and its
  logit is the likelihood-to-evidence ratio. It halves the mutation-rate error with intervals 3–4×
  narrower, and needs no new simulations for a new observation.
- **A single network is overconfident, and the ensemble fixes it.** One NRE's 90% intervals contain
  the truth only 86% of the time, the failure Hermans et al. (2022) document as "a trust crisis in
  simulation-based inference". Averaging five independently trained estimators brings coverage to
  93–98%, passes simulation-based calibration (Talts et al., 2018) for two of the three parameters,
  and is also the most accurate method.
- **Phenotypic noise is barely identifiable.** Every method's interval for it spans most of the
  prior. The summaries carry little information about noise, and the honest answer is a wide
  posterior, which the calibrated methods give.
- **Data efficiency.** NRE trained on 1,000 simulations already matches ABC run on 20,000 for the
  mutation rate (0.028).

Figures: `output/plots/sbi_calibration.png` (rank-CDF calibration per parameter) and
`output/plots/sbi_posterior_example.png`.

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
