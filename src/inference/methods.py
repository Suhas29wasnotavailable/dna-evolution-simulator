"""Two ways to infer parameters from a simulator you can run but cannot write a likelihood for.

**Rejection ABC** (approximate Bayesian computation; Pritchard et al., 1999) is the classic: keep the
parameter draws whose simulations land nearest the observation. It needs no training, and it pays
for that with a hard trade-off: a tight acceptance region gives an accurate posterior from very few
samples; a loose one gives many samples of the wrong posterior.

**Neural ratio estimation** (NRE; Hermans, Begy & Louppe, 2020) is *amortised* simulation-based
inference. A classifier learns to tell (parameters, observation) pairs that belong together from
pairs shuffled apart. Its logit is then an estimate of log p(x | θ) / p(x), so the posterior for any
new observation is the prior reweighted by it -- with no new simulations, in milliseconds. The
simulation budget is spent once, up front, and every later observation is nearly free.

Both are evaluated on the same simulation bank, so differences are the method's.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src.inference.simulator import Prior


@dataclass
class Posterior:
    """Weighted samples in the working space."""

    samples: np.ndarray
    weights: np.ndarray

    def mean(self) -> np.ndarray:
        return (self.samples * self.weights[:, None]).sum(0)

    def interval(self, level: float) -> np.ndarray:
        """Central credible interval per parameter, shape (3, 2)."""
        out = []
        for j in range(self.samples.shape[1]):
            order = np.argsort(self.samples[:, j])
            cdf = np.cumsum(self.weights[order])
            lo = self.samples[order, j][np.searchsorted(cdf, (1 - level) / 2)]
            hi = self.samples[order, j][min(np.searchsorted(cdf, (1 + level) / 2), len(cdf) - 1)]
            out.append((lo, hi))
        return np.array(out)

    def rank(self, truth: np.ndarray) -> np.ndarray:
        """Posterior CDF at the true value, per parameter (uniform if calibrated)."""
        return np.array([self.weights[self.samples[:, j] <= truth[j]].sum()
                         for j in range(self.samples.shape[1])])


class RejectionABC:
    def __init__(self, z_bank: np.ndarray, x_bank: np.ndarray, accept: float = 0.01) -> None:
        self.scaler = StandardScaler().fit(x_bank)
        self.x = self.scaler.transform(x_bank)
        self.z = z_bank
        self.k = max(int(accept * len(z_bank)), 10)

    def posterior(self, x_obs: np.ndarray) -> Posterior:
        d = np.linalg.norm(self.x - self.scaler.transform(x_obs[None])[0], axis=1)
        keep = np.argsort(d)[: self.k]
        return Posterior(self.z[keep], np.full(self.k, 1.0 / self.k))


class NeuralRatioEstimator:
    """Amortised NRE with an MLP classifier and importance resampling from the prior."""

    def __init__(self, prior: Prior = Prior(), hidden: tuple[int, ...] = (128, 128, 64),
                 seed: int = 0, n_prior: int = 20_000) -> None:
        self.prior = prior
        self.seed = seed
        self.clf = MLPClassifier(hidden_layer_sizes=hidden, early_stopping=True,
                                 validation_fraction=0.1, max_iter=400, alpha=1e-4,
                                 learning_rate_init=1e-3, random_state=seed)
        self.n_prior = n_prior
        self.theta_scaler = StandardScaler()
        self.x_scaler = StandardScaler()

    def _features(self, z: np.ndarray, x: np.ndarray) -> np.ndarray:
        return np.hstack([self.theta_scaler.transform(z), self.x_scaler.transform(x)])

    def fit(self, z: np.ndarray, x: np.ndarray, contrastive: int = 4) -> NeuralRatioEstimator:
        rng = np.random.default_rng(self.seed)
        self.theta_scaler.fit(z)
        self.x_scaler.fit(x)
        joint = self._features(z, x)
        # Several independent shuffles per joint pair: more marginal pairs at no simulation cost.
        marginal = np.vstack([self._features(z[rng.permutation(len(z))], x)
                              for _ in range(contrastive)])
        features = np.vstack([joint, marginal])
        labels = np.r_[np.ones(len(joint)), np.zeros(len(marginal))]
        self.log_ratio_offset = np.log(contrastive)  # class imbalance shifts the logit
        self.clf.fit(features, labels)
        self.prior_draws = self.prior.sample(self.n_prior, rng)
        return self

    def log_ratio(self, z: np.ndarray, x_obs: np.ndarray) -> np.ndarray:
        feats = self._features(z, np.repeat(x_obs[None], len(z), axis=0))
        p = np.clip(self.clf.predict_proba(feats)[:, 1], 1e-9, 1 - 1e-9)
        return np.log(p) - np.log1p(-p) + self.log_ratio_offset

    def posterior(self, x_obs: np.ndarray) -> Posterior:
        """Prior draws weighted by the estimated likelihood-to-evidence ratio."""
        lr = self.log_ratio(self.prior_draws, x_obs)
        w = np.exp(lr - lr.max())
        return Posterior(self.prior_draws, w / w.sum())


class NREEnsemble:
    """Several ratio estimators from different seeds, posterior weights averaged.

    A single neural ratio estimator tends to be overconfident: its posterior is too narrow and
    misses the truth more often than its stated level (Hermans et al., 2022, "A Trust Crisis in
    Simulation-Based Inference?"). Averaging the posteriors of independently trained members is the
    simplest remedy that paper evaluates: where the members disagree, the mixture widens.
    """

    def __init__(self, prior: Prior = Prior(), members: int = 5, seed: int = 0) -> None:
        self.members = [NeuralRatioEstimator(prior, seed=seed + i) for i in range(members)]

    def fit(self, z: np.ndarray, x: np.ndarray) -> NREEnsemble:
        for m in self.members:
            m.fit(z, x)
        return self

    def posterior(self, x_obs: np.ndarray) -> Posterior:
        parts = [m.posterior(x_obs) for m in self.members]
        samples = np.vstack([p.samples for p in parts])
        weights = np.concatenate([p.weights for p in parts]) / len(parts)
        return Posterior(samples, weights)
