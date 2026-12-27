"""
Tests for MultiFidelitySimulator across optimization, open-loop RL, and
intrusive closed-loop RL workflows.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
import shutil

import numpy as np
import pytest
import xarray as xr

import uqtopus as uqt
from uqtopus import AdaptiveSimulator, MultiFidelitySimulator, OpenFOAMSimulator

DT_KEY = "constant__transportProperties__DT"
CELLS_KEY = "system__blockMeshDict__cells"

MESH_ALLRUN = """#!/bin/sh
DT=$(sed -n 's/^DT[[:space:]]*//p' constant/transportProperties | tr -d ';')
CELLS=$(sed -n 's/^cells[[:space:]]*//p' system/blockMeshDict | tr -d ';')
mkdir -p 1
printf '%s %s\\n' "$DT" "$CELLS" > 1/T
"""


class BiasSimulator:
    """
    Lightweight simulator whose response equals (x - bias)^2 for a scalar
    parameter, standing in for a mesh level with a known discretization offset.
    """

    def __init__(self, bias: float, output_path: Path, fixed_params: dict | None = None) -> None:
        self.bias = bias
        self.template_path = output_path / "template"
        self.solver_script = "Allrun"
        self.output_path = output_path
        self.qoi_variables = ["T"]
        self.qoi_times = ["1"]
        self.fixed_params = dict(fixed_params) if fixed_params is not None else {}
        self.calls: list[dict] = []
        self.steps: list[int | None] = []

    def reset(self) -> None:
        self.calls.clear()

    def run(self, params, step=None, verbose=False, cleanup=False, overwrite=True) -> xr.Dataset:
        merged = {**self.fixed_params, **params}
        self.calls.append(merged)
        self.steps.append(step)
        x = float(merged[DT_KEY])
        value = (x - self.bias) ** 2
        return xr.Dataset(
            {"T": (("time", "cell"), np.full((1, 3), value))},
            coords={"time": [1.0]},
        )

    def run_batch(self, params_list, n_jobs=-1, verbose=False, cleanup=False, overwrite=True):
        return [self.run(p, verbose=verbose, cleanup=cleanup, overwrite=overwrite) for p in params_list]


class ConstantEmulator:
    """Minimal surrogate returning a constant dataset and zero uncertainty."""

    def predict(self, params):
        return xr.Dataset({"T": (("time", "cell"), np.zeros((1, 2)))}, coords={"time": [1.0]}), 0.0


def make_mesh_template(root: Path, cells: int, script_name: str = "Allrun") -> Path:
    """Create a minimal OpenFOAM-like case template with a baked-in mesh resolution."""
    (root / "constant").mkdir(parents=True)
    (root / "system").mkdir(parents=True)
    (root / "constant" / "transportProperties").write_text("DT  {{ DT }};\n")
    (root / "system" / "blockMeshDict").write_text(f"cells  {cells};\n")
    script = root / script_name
    script.write_text(MESH_ALLRUN)
    script.chmod(0o755)
    return root


def make_parametric_template(root: Path) -> Path:
    """Create a single template whose mesh cell count is also a Jinja parameter."""
    (root / "constant").mkdir(parents=True)
    (root / "system").mkdir(parents=True)
    (root / "constant" / "transportProperties").write_text("DT  {{ DT }};\n")
    (root / "system" / "blockMeshDict").write_text("cells  {{ cells }};\n")
    script = root / "Allrun"
    script.write_text(MESH_ALLRUN)
    script.chmod(0o755)
    return root


def _parse_two_numbers(run_path: str, variables, time_dirs) -> xr.Dataset:
    dt_str, cells_str = (Path(run_path) / "1" / "T").read_text().split()
    return xr.Dataset(
        {"T": (("time",), [float(dt_str)]), "cells": (("time",), [float(cells_str)])},
        coords={"time": [1.0]},
    )


def _scalar_metric(ds: xr.Dataset) -> float:
    return float(ds["T"].values[-1].mean())


def _residual_metric(ds: xr.Dataset) -> np.ndarray:
    return np.array([float(ds["T"].values[-1].mean())])


def _grid_search(fn, low: float, high: float, n: int = 21) -> float:
    grid = np.linspace(low, high, n)
    scores = [fn(np.array([x])) for x in grid]
    return float(grid[int(np.argmin(scores))])


# ---------------------------------------------------------------------------
# construction and validation
# ---------------------------------------------------------------------------

def test_exports_from_top_level_package():
    assert uqt.MultiFidelitySimulator is MultiFidelitySimulator


def test_construction_validation(tmp_path):
    sim = BiasSimulator(0.0, tmp_path / "c")

    with pytest.raises(ValueError, match="at least one level"):
        MultiFidelitySimulator({})

    with pytest.raises(ValueError, match="duplicate level name"):
        MultiFidelitySimulator([("coarse", sim), ("coarse", sim)])

    with pytest.raises(ValueError, match="single path segment"):
        MultiFidelitySimulator({"../escape": sim})

    with pytest.raises(ValueError, match="single path segment"):
        MultiFidelitySimulator({"coarse/sub": sim})

    with pytest.raises(KeyError, match="unknown level"):
        MultiFidelitySimulator({"coarse": sim}, start="fine")


def test_from_templates_validates_folders_and_scripts_upfront(tmp_path):
    coarse = make_mesh_template(tmp_path / "coarse", cells=7)
    missing_script = tmp_path / "fine"
    missing_script.mkdir()

    with pytest.raises(FileNotFoundError, match="does not exist"):
        MultiFidelitySimulator.from_templates(
            {"coarse": coarse, "fine": tmp_path / "missing"},
            output_path=tmp_path / "out",
            qoi_variables=["T"],
        )

    with pytest.raises(FileNotFoundError, match="Solver script"):
        MultiFidelitySimulator.from_templates(
            {"coarse": coarse, "fine": missing_script},
            output_path=tmp_path / "out",
            qoi_variables=["T"],
        )

    with pytest.raises(TypeError, match="mapping"):
        MultiFidelitySimulator.from_templates(
            str(coarse),
            output_path=tmp_path / "out",
            qoi_variables=["T"],
        )

    with pytest.raises(KeyError, match="fixed_params"):
        MultiFidelitySimulator.from_templates(
            {"coarse": coarse},
            output_path=tmp_path / "out",
            qoi_variables=["T"],
            fixed_params={"unknown": {CELLS_KEY: 7}},
        )

    with pytest.raises(KeyError, match="solver_script"):
        MultiFidelitySimulator.from_templates(
            {"coarse": coarse},
            solver_script={"coarse": "Allrun", "extra": "Allrun"},
            output_path=tmp_path / "out",
            qoi_variables=["T"],
        )


def test_from_templates_accepts_sequence_and_per_level_solver_scripts(tmp_path):
    coarse = make_mesh_template(tmp_path / "mesh_coarse", cells=7, script_name="Allrun.serial")
    fine = make_mesh_template(tmp_path / "mesh_fine", cells=21, script_name="Allrun.parallel")

    mf = MultiFidelitySimulator.from_templates(
        [coarse, fine],
        solver_script={"mesh_coarse": "Allrun.serial", "mesh_fine": "Allrun.parallel"},
        output_path=tmp_path / "exp",
        qoi_variables=["T"],
    )

    assert mf.level_names == ("mesh_coarse", "mesh_fine")
    assert mf.template_path == coarse
    assert mf.solver_script == "Allrun.serial"
    assert mf.output_path == tmp_path / "exp" / "mesh_coarse"

    mf.promote()
    assert mf.template_path == fine
    assert mf.solver_script == "Allrun.parallel"
    assert mf.output_path == tmp_path / "exp" / "mesh_fine"


# ---------------------------------------------------------------------------
# navigation and context management
# ---------------------------------------------------------------------------

def test_navigation_and_context_manager(tmp_path):
    mf = MultiFidelitySimulator(
        {
            "coarse": BiasSimulator(0.4, tmp_path / "coarse"),
            "medium": BiasSimulator(0.48, tmp_path / "medium"),
            "fine": BiasSimulator(0.5, tmp_path / "fine"),
        }
    )

    assert len(mf) == 3
    assert "medium" in mf and "other" not in mf
    assert mf.current_level == "coarse"
    assert not mf.is_finest

    with pytest.raises(IndexError, match="coarsest"):
        mf.demote()

    assert mf.promote() == "medium"
    assert mf.promote() == "fine"
    assert mf.is_finest

    with pytest.raises(IndexError, match="finest"):
        mf.promote()

    assert mf.demote() == "medium"
    assert mf.set_level("coarse") == "coarse"

    with mf.using("fine") as fine_sim:
        assert mf.current_level == "fine"
        assert fine_sim is mf["fine"]
    assert mf.current_level == "coarse"

    with pytest.raises(RuntimeError, match="boom"):
        with mf.using("fine"):
            raise RuntimeError("boom")
    assert mf.current_level == "coarse"


def test_iteration_starts_from_current_level_for_resume(tmp_path):
    mf = MultiFidelitySimulator(
        {
            "coarse": BiasSimulator(0.4, tmp_path / "coarse"),
            "medium": BiasSimulator(0.48, tmp_path / "medium"),
            "fine": BiasSimulator(0.5, tmp_path / "fine"),
        },
        start="medium",
    )

    visited = []
    for name in mf:
        visited.append((name, mf.current_level))

    assert visited == [("medium", "medium"), ("fine", "fine")]


# ---------------------------------------------------------------------------
# normal optimization and real template execution
# ---------------------------------------------------------------------------

def test_optimization_uses_one_objective_callable_across_levels(tmp_path):
    mf = MultiFidelitySimulator(
        {
            "coarse": BiasSimulator(0.42, tmp_path / "coarse"),
            "fine": BiasSimulator(0.50, tmp_path / "fine"),
        }
    )

    objective = mf.as_objective(_scalar_metric, [DT_KEY])
    residual = mf.as_residual(_residual_metric, [DT_KEY])

    x_coarse = _grid_search(objective, 0.0, 1.0, n=11)
    assert x_coarse == pytest.approx(0.4)

    mf.promote()
    x_fine = _grid_search(objective, x_coarse - 0.15, x_coarse + 0.15, n=7)
    assert x_fine == pytest.approx(0.5)
    assert residual(np.array([0.5])) == pytest.approx([0.0])

    assert mf.runs_by_level == {"coarse": 11, "fine": 8}
    assert mf.run_count == 19
    assert mf.wall_time_by_level["coarse"] >= 0.0
    assert mf.wall_time_by_level["fine"] >= 0.0


def test_run_and_run_batch_tag_datasets_and_support_adaptive_simulator(tmp_path):
    coarse_real = BiasSimulator(0.4, tmp_path / "coarse")
    adaptive = AdaptiveSimulator(
        real_simulator=coarse_real,
        emulator=ConstantEmulator(),
        threshold=1.0,
    )
    fine_sim = BiasSimulator(0.5, tmp_path / "fine")
    mf = MultiFidelitySimulator({"coarse": adaptive, "fine": fine_sim})

    ds_coarse = mf.run({DT_KEY: 0.4})
    assert ds_coarse.attrs["level"] == "coarse"
    assert adaptive.emulated_runs == 1

    mf.promote()
    batch = mf.run_batch([{DT_KEY: 0.45}, {DT_KEY: 0.55}])
    assert [ds.attrs["level"] for ds in batch] == ["fine", "fine"]
    assert mf.runs_by_level == {"coarse": 1, "fine": 2}


@pytest.mark.skipif(shutil.which("rsync") is None, reason="run_simulation uses rsync")
def test_from_templates_runs_separate_mesh_folders(tmp_path, monkeypatch):
    monkeypatch.setattr("uqtopus.simulation.parse_openfoam_case", _parse_two_numbers)

    coarse = make_mesh_template(tmp_path / "coarse", cells=7)
    fine = make_mesh_template(tmp_path / "fine", cells=21)
    mf = MultiFidelitySimulator.from_templates(
        {"coarse": coarse, "fine": fine},
        output_path=tmp_path / "runs",
        qoi_variables=["T"],
    )

    seen_cells = {}
    for level in mf:
        ds = mf.run({DT_KEY: 0.12})
        seen_cells[level] = (ds.attrs["level"], float(ds["cells"].values[0]))

    assert seen_cells == {"coarse": ("coarse", 7.0), "fine": ("fine", 21.0)}
    assert (tmp_path / "runs" / "coarse" / "run_0000" / "1" / "T").exists()
    assert (tmp_path / "runs" / "fine" / "run_0000" / "1" / "T").exists()
    assert mf.runs_by_level == {"coarse": 1, "fine": 1}


@pytest.mark.skipif(shutil.which("rsync") is None, reason="run_simulation uses rsync")
def test_from_templates_runs_one_parametric_template_with_fixed_params(tmp_path, monkeypatch):
    monkeypatch.setattr("uqtopus.simulation.parse_openfoam_case", _parse_two_numbers)

    case = make_parametric_template(tmp_path / "plate")
    mf = MultiFidelitySimulator.from_templates(
        {"coarse": case, "fine": case},
        output_path=tmp_path / "runs",
        qoi_variables=["T"],
        fixed_params={
            "coarse": {CELLS_KEY: 7},
            "fine": {CELLS_KEY: 21},
        },
    )

    ds_coarse = mf.run({DT_KEY: 0.1})
    mf.promote()
    ds_fine = mf.run({DT_KEY: 0.1})
    ds_override = mf.run({DT_KEY: 0.1, CELLS_KEY: 99})

    assert float(ds_coarse["cells"].values[0]) == 7.0
    assert float(ds_fine["cells"].values[0]) == 21.0
    assert float(ds_override["cells"].values[0]) == 99.0


# ---------------------------------------------------------------------------
# OpenLoopEnv integration
# ---------------------------------------------------------------------------

def test_open_loop_env_keeps_promoted_level_across_resets(tmp_path):
    gym = pytest.importorskip("gymnasium")
    assert gym is not None
    from uqtopus.envs import OpenLoopEnv

    coarse = BiasSimulator(0.4, tmp_path / "coarse")
    fine = BiasSimulator(0.5, tmp_path / "fine")
    mf = MultiFidelitySimulator({"coarse": coarse, "fine": fine})

    env = OpenLoopEnv(
        simulator=mf,
        param_ranges={DT_KEY: (0.0, 1.0)},
        observation_fn=lambda ds: ds["T"].values,
        reward_fn=lambda ds: -float(ds["T"].mean()),
        obs_shape=(3,),
    )

    env.reset(seed=0)
    _, _, _, _, info_coarse = env.step(np.array([0.4], dtype=np.float32))
    assert info_coarse["dataset"].attrs["level"] == "coarse"

    mf.promote()
    env.reset(seed=0)
    assert mf.current_level == "fine"
    _, _, _, _, info_fine = env.step(np.array([0.5], dtype=np.float32))
    assert info_fine["dataset"].attrs["level"] == "fine"
    assert len(fine.calls) == 2


# ---------------------------------------------------------------------------
# closed-loop RL integration (ClosedLoopRunner + PPO)
# ---------------------------------------------------------------------------

def _fake_rl_solver(seen: list, spec, case_dir: Path, params: dict) -> None:
    """Write a minimal valid trajectory and record case_dir plus fixed_params."""
    seen.append((case_dir, dict(params)))
    n_steps = 4
    t_dir = case_dir / "postProcessing" / "uqtopusPolicy" / "0"
    t_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in range(1, n_steps + 1):
        obs = " ".join("0.0" for _ in range(spec.obs_dim))
        act = " ".join("0.0" for _ in range(spec.act_dim))
        rows.append(f"{k * spec.control_interval:g} {obs} {act}\n")
    header = (
        f"# specHash {spec.hash}\n"
        "# seed 0\n"
        f"# completedSteps {n_steps}\n"
    )
    (t_dir / "trajectory.dat").write_text(header + "".join(rows))


def test_closed_loop_rl_switches_levels_under_caller_control(tmp_path):
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("onnxruntime")

    import uqtopus.rl as rl
    from uqtopus.rl.algos import PPO

    coarse = make_mesh_template(tmp_path / "coarse", cells=7)
    fine = make_mesh_template(tmp_path / "fine", cells=21)
    mf = MultiFidelitySimulator.from_templates(
        {"coarse": coarse, "fine": fine},
        output_path=tmp_path / "rl_runs",
        fixed_params={"coarse": {CELLS_KEY: 7}, "fine": {CELLS_KEY: 21}},
    )

    spec = rl.PolicySpec(
        observation=rl.ObservationSpec(
            sources=(rl.ProbeSource(field_name="T", positions=[(0.0, 0.0, 0.0)]),)
        ),
        action=rl.ActionSpec(name="S", targets="heater", low=0.0, high=1.0),
        control_interval=0.5,
    )
    seen: list[tuple[Path, dict]] = []
    runner = rl.ClosedLoopRunner(
        mf,
        spec,
        reward_fn=lambda ds: np.zeros(ds.sizes["time"]),
        controller_keys="system__controlDict__controller",
        run_fn=partial(_fake_rl_solver, seen, spec),
    )
    model = PPO(
        "MlpPolicy",
        runner,
        n_episodes=2,
        n_jobs=2,
        export_dir=tmp_path / "policies",
        batch_size=8,
        n_epochs=2,
        seed=0,
    )

    iterations_by_level = {"coarse": 2, "fine": 1}
    episodes_by_level = {"coarse": 2, "fine": 3}

    for level in mf:
        model.n_episodes = episodes_by_level[level]
        for _ in range(iterations_by_level[level]):
            model.learn(total_timesteps=1, reset_num_timesteps=False)

    assert len(model.artifacts) == 3
    assert len(list((tmp_path / "rl_runs" / "coarse").glob("iter*_ep*"))) == 4
    assert len(list((tmp_path / "rl_runs" / "fine").glob("iter*_ep*"))) == 3
    assert mf.runs_by_level == {"coarse": 4, "fine": 3}
    assert mf.run_count == 7

    coarse_levels = [ep.attrs["level"] for r in model.rollouts[:2] for ep in r.episodes]
    fine_levels = [ep.attrs["level"] for r in model.rollouts[2:] for ep in r.episodes]
    assert coarse_levels == ["coarse"] * 4
    assert fine_levels == ["fine"] * 3

    coarse_cells = [p[CELLS_KEY] for path, p in seen if path.parent.name == "coarse"]
    fine_cells = [p[CELLS_KEY] for path, p in seen if path.parent.name == "fine"]
    assert coarse_cells == [7] * 4
    assert fine_cells == [21] * 3

    mf.set_level("coarse")
    artifact = model.export_current_policy(tmp_path / "policies" / "eval.onnx")
    with mf.using("fine"):
        eval_rollout = runner.collect(artifact, n_episodes=1, deterministic=True)
    assert mf.current_level == "coarse"
    assert eval_rollout.episodes[0].attrs["level"] == "fine"
    assert mf.runs_by_level == {"coarse": 4, "fine": 4}
