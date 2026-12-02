"""Simulation-based inference, checked on a problem whose answer is known in closed form.

A Gaussian simulator x ~ N(theta, s^2) with a uniform prior has an analytic posterior, so the methods
can be tested for correctness (posterior mean and width) and for calibration, in seconds, without
running the evolution simulator thousands of times.
"""
import numpy as np
import pytest

from src.inference.methods import NeuralRatioEstimator, Posterior, RejectionABC
from src.inference.simulator import PARAM_NAMES, SUMMARY_NAMES, Prior, simulate

NOISE = np.array([0.3, 1.0, 0.5])


def toy_bank(n, seed):
    rng = np.random.default_rng(seed)
    z = Prior().sample(n, rng)
    x = z + rng.normal(0.0, NOISE, z.shape)
    return z, x


def test_prior_draws_stay_in_bounds_and_map_to_simulator_parameters():
    prior = Prior()
    z = prior.sample(1000, np.random.default_rng(0))
    assert ((z >= prior.bounds[:, 0]) & (z <= prior.bounds[:, 1])).all()
    p = Prior.to_params(z[0])
    assert set(p) == set(PARAM_NAMES)
    assert 0.005 <= p["mutation_rate"] <= 0.2


def test_the_simulator_returns_every_summary_statistic():
    x = simulate(np.array([np.log(0.05), 55.0, 5.6]), seed=1)
    assert x.shape == (len(SUMMARY_NAMES),)
    assert np.isfinite(x).all()


def test_posterior_intervals_and_ranks():
    samples = np.linspace(0, 1, 1001)[:, None].repeat(3, axis=1)
    post = Posterior(samples, np.full(1001, 1 / 1001))
    assert post.interval(0.9)[0] == pytest.approx([0.05, 0.95], abs=2e-3)
    assert post.rank(np.array([0.25, 0.5, 0.75])) == pytest.approx([0.25, 0.5, 0.75], abs=2e-3)


@pytest.mark.parametrize("method", ["abc", "nre"])
def test_methods_recover_a_known_posterior(method):
    z, x = toy_bank(6000, 1)
    model = (RejectionABC(z, x, 0.02) if method == "abc"
             else NeuralRatioEstimator(seed=0, n_prior=20_000).fit(z, x))
    z_test, x_test = toy_bank(60, 2)
    errors, inside = [], []
    for truth, obs in zip(z_test, x_test):
        post = model.posterior(obs)
        errors.append(np.abs(post.mean() - truth))
        lo, hi = post.interval(0.9).T
        inside.append((lo <= truth) & (truth <= hi))
    # The posterior sd is at most the noise; the mean should be within about that of the truth.
    assert (np.mean(errors, 0) < 1.5 * NOISE).all()
    # 90% intervals should cover roughly 90% of the time.
    assert (np.mean(inside, 0) > 0.75).all()
