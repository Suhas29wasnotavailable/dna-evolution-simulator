"""Simulation-based inference experiment: can the parameters be recovered, and is the uncertainty honest?

1. Simulate a bank of populations from the prior (parameters known).
2. Fit neural ratio estimation on it; configure rejection ABC on it.
3. On held-out simulations -- whose true parameters the methods never saw -- infer the posterior
   and score it:

   * **error**: posterior-mean error, as a share of the prior's range (0.29 is what the prior mean
     alone achieves for a uniform prior);
   * **sharpness**: 90% credible interval width, as a share of the prior's range;
   * **calibration**: how often the 50% and 90% intervals contain the truth (should be 50% and 90%),
     and simulation-based calibration (Talts et al., 2018): the posterior CDF at the true value
     should be uniform, tested with Kolmogorov-Smirnov.

A posterior can be sharp and wrong. Calibration is what says whether its uncertainty can be trusted.

Run: ``python main.py --sbi``. Writes ``output/reports/sbi_report.txt`` and
``output/plots/sbi_*.png``.
"""

from __future__ import annotations

import time

import numpy as np
from scipy import stats as st

from config import OUTPUT_DIR
from src.inference.methods import NeuralRatioEstimator, NREEnsemble, RejectionABC
from src.inference.simulator import PARAM_NAMES, Prior, simulate_bank

LABELS = ("log mutation rate", "fitness threshold", "noise SD")


def score(method, z_test: np.ndarray, x_test: np.ndarray, prior: Prior) -> dict:
    width = prior.bounds[:, 1] - prior.bounds[:, 0]
    errors, widths, in50, in90, ranks = [], [], [], [], []
    started = time.perf_counter()
    for z, x in zip(z_test, x_test, strict=True):
        post = method.posterior(x)
        errors.append(np.abs(post.mean() - z) / width)
        i50, i90 = post.interval(0.5), post.interval(0.9)
        widths.append((i90[:, 1] - i90[:, 0]) / width)
        in50.append((i50[:, 0] <= z) & (z <= i50[:, 1]))
        in90.append((i90[:, 0] <= z) & (z <= i90[:, 1]))
        ranks.append(post.rank(z))
    ranks = np.array(ranks)
    return {
        "error": np.mean(errors, 0), "width90": np.mean(widths, 0),
        "cover50": np.mean(in50, 0), "cover90": np.mean(in90, 0),
        "sbc_p": np.array([st.kstest(ranks[:, j], "uniform").pvalue for j in range(3)]),
        "ranks": ranks, "ms": 1000 * (time.perf_counter() - started) / len(z_test),
    }


def main(n_train: int = 20_000, n_test: int = 300, seed: int = 7) -> str:
    prior = Prior()
    t = time.time()
    cache = OUTPUT_DIR / "datasets" / f"sbi_bank_{n_train + n_test}_{seed}.npz"
    if cache.is_file():
        stored = np.load(cache)
        z, x = stored["z"], stored["x"]
    else:
        z, x = simulate_bank(n_train + n_test, seed=seed, prior=prior)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, z=z, x=x)
    sim_seconds = time.time() - t
    z_train, x_train, z_test, x_test = z[:n_train], x[:n_train], z[n_train:], x[n_train:]

    t = time.time()
    nre = NeuralRatioEstimator(prior, seed=seed).fit(z_train, x_train)
    fit_seconds = time.time() - t
    results = {
        "Rejection ABC, nearest 1%": score(RejectionABC(z_train, x_train, 0.01), z_test, x_test, prior),
        "Rejection ABC, nearest 0.2%": score(RejectionABC(z_train, x_train, 0.002), z_test, x_test, prior),
        "Neural ratio estimation": score(nre, z_test, x_test, prior),
        "NRE, ensemble of 5": score(NREEnsemble(prior, members=5, seed=seed).fit(z_train, x_train),
                                    z_test, x_test, prior),
    }

    # Data efficiency: NRE trained on smaller banks, scored on the same held-out set.
    budget = {}
    for n in (1_000, 5_000, n_train):
        model = nre if n == n_train else NeuralRatioEstimator(prior, seed=seed).fit(z_train[:n], x_train[:n])
        budget[n] = score(model, z_test, x_test, prior)["error"]

    lines = [
        "SIMULATION-BASED INFERENCE",
        "=" * 78,
        f"Simulations: {n_train:,} for training, {n_test} held out ({sim_seconds:.0f} s to simulate, "
        f"NRE trained in {fit_seconds:.0f} s).",
        "Each simulation: 200 organisms, 30 generations, summarised by 14 statistics.",
        "Errors and widths are shares of the prior range; a posterior equal to the prior scores",
        "about 0.25 error and 0.90 width. Coverage should equal the nominal level.",
        "",
    ]
    for name, r in results.items():
        lines.append(name)
        lines.append(f"  {'parameter':<20}{'error':>8}{'90% width':>11}{'50% cov.':>10}"
                     f"{'90% cov.':>10}{'SBC p':>8}")
        for j, label in enumerate(LABELS):
            lines.append(f"  {label:<20}{r['error'][j]:>8.3f}{r['width90'][j]:>11.3f}"
                         f"{100 * r['cover50'][j]:>9.0f}%{100 * r['cover90'][j]:>9.0f}%"
                         f"{r['sbc_p'][j]:>8.2f}")
        lines.append(f"  inference time per observation: {r['ms']:.1f} ms")
        lines.append("")
    lines.append("NRE error by training-bank size (log rate / threshold / noise):")
    for n, err in budget.items():
        lines.append(f"  {n:>6,} simulations: " + " / ".join(f"{e:.3f}" for e in err))
    report = "\n".join(lines)
    out = OUTPUT_DIR / "reports" / "sbi_report.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report + "\n")
    _figures(results, nre, z_test, x_test, prior)
    print(report)
    return report


def _figures(results, nre, z_test, x_test, prior) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs = OUTPUT_DIR / "plots"
    figs.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for j, ax in enumerate(axes):
        for name, r in results.items():
            ranks = np.sort(r["ranks"][:, j])
            ax.plot(ranks, np.linspace(0, 1, len(ranks)), label=name)
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_title(LABELS[j])
        ax.set_xlabel("posterior CDF at the true value")
    axes[0].set_ylabel("share of held-out runs")
    axes[0].legend(fontsize=7)
    fig.suptitle("Simulation-based calibration: on the diagonal means honest uncertainty")
    fig.tight_layout()
    fig.savefig(figs / "sbi_calibration.png", dpi=130)

    post = nre.posterior(x_test[0])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0))
    for j, ax in enumerate(axes):
        ax.hist(post.samples[:, j], bins=40, weights=post.weights, color="#3b7dd8", alpha=0.8)
        ax.axvline(z_test[0, j], color="crimson", lw=2, label="true value")
        ax.set_xlim(*prior.bounds[j])
        ax.set_title(LABELS[j])
    axes[0].legend(fontsize=8)
    fig.suptitle("NRE posterior for one held-out population")
    fig.tight_layout()
    fig.savefig(figs / "sbi_posterior_example.png", dpi=130)


if __name__ == "__main__":
    main()
