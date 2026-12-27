"""
Tests for training one model across fidelity levels.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

from uqtopus import OpenFOAMSimulator
from uqtopus.rl.algos import PPO
from uqtopus.rl.levels import Level, train_levels, validation_return

from conftest import fake_solver, make_runner, make_spec


def layer_sampler(rng):
    """Draws one of five layers."""
    return {"layer": int(rng.integers(1, 6))}


def still_score(model, level):
    """A score that never changes."""
    return 1.0


def rising_score(model, level):
    """A score that grows with every policy exported."""
    return float(len(model.artifacts))


def count_iterations(seen, model, level):
    seen.append(level.name)


def recording_solver(seen, spec, case_dir, params):
    """The fake solver, keeping the layer and the controller block of each case."""
    seen.append((params.get("layer"), params["system__controlDict__controller"]))
    fake_solver(spec)(case_dir, params)


def level_runner(simulator, spec, folder, **kwargs):
    """A runner of the fake solver writing its cases in folder."""
    moved = OpenFOAMSimulator(
        template_path=simulator.template_path,
        solver_script="Allrun",
        output_path=folder,
        qoi_variables=["p"],
    )
    return make_runner(moved, spec, **kwargs)


def small_model(runner, tmp_path):
    return PPO("MlpPolicy", runner, n_episodes=2, export_dir=tmp_path / "policies",
               batch_size=8, n_epochs=2, seed=0)


@pytest.fixture
def levels(simulator, spec, tmp_path):
    return [
        Level("coarse", level_runner(simulator, spec, tmp_path / "coarse"), iterations=2),
        Level("fine", level_runner(simulator, spec, tmp_path / "fine"), iterations=1, n_episodes=3),
    ]


def test_each_level_runs_its_iterations_on_its_own_runner(levels, tmp_path):
    model = small_model(levels[0].runner, tmp_path)
    seen = []
    history = train_levels(model, levels, on_iteration=partial(count_iterations, seen))

    assert seen == ["coarse", "coarse", "fine"]
    assert len(model.artifacts) == 3
    assert len(list((tmp_path / "coarse").glob("iter*_ep*"))) == 2 * 2
    assert len(list((tmp_path / "fine").glob("iter*_ep*"))) == 3
    iterations = [e["iteration"] for e in history if e["event"] == "iteration"]
    assert iterations == [0, 1, 2]
    assert [e["reason"] for e in history if e["event"] == "done"] == ["iterations"] * 2


def test_a_still_score_moves_the_model_on_early(levels, tmp_path):
    model = small_model(levels[0].runner, tmp_path)
    history = train_levels(model, [Level("coarse", levels[0].runner, iterations=5), levels[1]],
                           score=still_score, every=1, tolerance=0.1)

    coarse = [e for e in history if e["level"] == "coarse"]
    assert [e["event"] for e in coarse] == ["enter", "iteration", "done"]
    assert coarse[-1]["reason"] == "converged"


def test_a_changing_score_keeps_the_model_on_the_level(levels, tmp_path):
    model = small_model(levels[0].runner, tmp_path)
    history = train_levels(model, levels[:1], score=rising_score, every=1, tolerance=0.1)

    assert sum(e["event"] == "iteration" for e in history) == 2
    assert history[-1]["reason"] == "iterations"


def test_a_saved_model_resumes_on_the_level_it_had_not_finished(levels, tmp_path):
    model = small_model(levels[0].runner, tmp_path)
    train_levels(model, levels[:1], save=tmp_path / "model")
    resumed = PPO.load(tmp_path / "model.zip", runner=levels[0].runner)
    history = train_levels(resumed, levels, save=tmp_path / "model")

    assert [e["level"] for e in history if e["event"] == "iteration"] == ["coarse", "coarse", "fine"]
    assert len(resumed.artifacts) == 3


def test_a_level_under_another_contract_is_refused(levels, simulator, tmp_path):
    other = make_spec(control_interval=0.8)
    model = small_model(levels[0].runner, tmp_path)
    with pytest.raises(ValueError, match="contract"):
        train_levels(model, [levels[0], Level("other", level_runner(simulator, other, tmp_path / "o"), 1)])


def test_validation_runs_the_given_samples_deterministically(simulator, spec, tmp_path):
    seen = []
    runner = level_runner(simulator, spec, tmp_path / "runs", sampler=layer_sampler,
                          run_fn=partial(recording_solver, seen, spec))
    model = small_model(runner, tmp_path)
    value = validation_return(model, Level("coarse", runner, iterations=1),
                              samples=[{"layer": 2}, {"layer": 4}])

    assert len(list((tmp_path / "runs").glob("validation0000_ep*"))) == 2
    assert sorted(layer for layer, _ in seen) == [2, 4]
    assert all("deterministic   yes;" in block for _, block in seen)
    assert np.isfinite(value)
