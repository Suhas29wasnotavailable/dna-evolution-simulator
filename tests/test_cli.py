"""Command-line settings outside the model's range are refused before a run starts."""
import argparse

import pytest

from main import build_config


def args(**overrides) -> argparse.Namespace:
    values = {"population": None, "generations": None, "mutation_rate": None, "seed": None,
              "sequence_length": None, "species": None, "threshold": None, "selection": None,
              "environment": None, "synthetic_founders": True, "allow_extinction": False}
    return argparse.Namespace(**{**values, **overrides})


def test_defaults_are_valid():
    config = build_config(args())
    assert config.fitness_threshold == 55.0


@pytest.mark.parametrize("overrides,message", [
    # Above the maximum fitness nobody passes selection and the run is all extinction rescue.
    ({"threshold": 500}, "threshold"),
    ({"threshold": -1}, "threshold"),
    ({"threshold": 500, "selection": "proportionate"}, "threshold"),
    ({"sequence_length": 40}, "Sequence length"),
    ({"sequence_length": 2}, "Sequence length"),
    ({"mutation_rate": 3}, "mutation rate"),
])
def test_out_of_range_settings_are_refused(overrides, message):
    with pytest.raises(ValueError, match=message):
        build_config(args(**overrides))


@pytest.mark.parametrize("overrides", [{"threshold": 0}, {"threshold": 100}, {"sequence_length": 30}])
def test_the_range_limits_themselves_are_allowed(overrides):
    build_config(args(**overrides))
