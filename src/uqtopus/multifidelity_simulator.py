"""
Multi-Fidelity Simulator

Wraps an ordered sequence of simulators of rising fidelity (such as meshes from
coarse to fine) behind the OpenFOAMSimulator interface. Level transitions,
iteration counts and stopping rules stay under caller control.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import partial
from pathlib import Path
import threading
import time
from typing import Any, Callable

import numpy as np
import xarray as xr

from .simulation import OpenFOAMSimulator


def _validate_level_name(name: str) -> str:
    """Validate that a level label is a non-empty single path segment."""
    if not isinstance(name, str) or not name or name in (".", ".."):
        raise ValueError(f"invalid level name: {name!r}")
    if "/" in name or "\\" in name or Path(name).name != name:
        raise ValueError(
            f"level name {name!r} must be a single path segment without separators"
        )
    return name


def _normalize_levels(
    levels: Mapping[str, Any] | Sequence[tuple[str, Any]],
) -> dict[str, Any]:
    """Build an ordered dict of validated level names to simulators."""
    items = list(levels.items()) if isinstance(levels, Mapping) else list(levels)
    if not items:
        raise ValueError("MultiFidelitySimulator requires at least one level")

    ordered: dict[str, Any] = {}
    for entry in items:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TypeError(
                "levels must be a mapping of name -> simulator or a sequence of "
                "(name, simulator) pairs"
            )
        name, simulator = entry
        _validate_level_name(name)
        if name in ordered:
            raise ValueError(f"duplicate level name: {name!r}")
        ordered[name] = simulator
    return ordered


def _normalize_templates(
    templates: Mapping[str, str | Path] | Sequence[str | Path],
) -> dict[str, Path]:
    """Build an ordered dict of level names to template paths."""
    if isinstance(templates, (str, Path)):
        raise TypeError(
            "templates must be a mapping of name -> path or a sequence of paths"
        )
    if isinstance(templates, Mapping):
        pairs = [(name, Path(path)) for name, path in templates.items()]
    else:
        pairs = [(Path(path).name, Path(path)) for path in templates]
    if not pairs:
        raise ValueError("from_templates requires at least one template path")

    ordered: dict[str, Path] = {}
    for name, path in pairs:
        _validate_level_name(name)
        if name in ordered:
            raise ValueError(
                f"duplicate level name {name!r}; pass a dict mapping explicit "
                "level names to template paths"
            )
        ordered[name] = path
    return ordered


def _tag_level(dataset: Any, level: str) -> Any:
    """Attach the level label to an xarray Dataset when supported."""
    if hasattr(dataset, "attrs"):
        dataset.attrs["level"] = level
    return dataset


def _evaluate_objective(
    simulator: "MultiFidelitySimulator",
    metric_fn: Callable[[xr.Dataset], float],
    param_keys: Sequence[str],
    params_array: np.ndarray,
) -> float:
    """Evaluate a scalar objective on the active level of simulator."""
    params = dict(zip(param_keys, np.asarray(params_array).tolist()))
    return metric_fn(simulator.run(params))


def _evaluate_residual(
    simulator: "MultiFidelitySimulator",
    residual_fn: Callable[[xr.Dataset], np.ndarray],
    param_keys: Sequence[str],
    params_array: np.ndarray,
) -> np.ndarray:
    """Evaluate a vector residual on the active level of simulator."""
    params = dict(zip(param_keys, np.asarray(params_array).tolist()))
    return np.asarray(residual_fn(simulator.run(params)))


class MultiFidelitySimulator:
    """
    Ordered hierarchy of simulators exposed through the OpenFOAMSimulator interface.

    Parameters:
        levels (Mapping[str, OpenFOAMSimulator] or Sequence[tuple[str, OpenFOAMSimulator]]):
            Fidelity levels ordered from lowest to highest.
        start (str or None): initial active level name. None starts at the first level.
    """

    def __init__(
        self,
        levels: Mapping[str, Any] | Sequence[tuple[str, Any]],
        *,
        start: str | None = None,
    ) -> None:
        self._levels: dict[str, Any] = _normalize_levels(levels)
        self._names: tuple[str, ...] = tuple(self._levels.keys())
        self._index: int = 0
        if start is not None:
            self.set_level(start)

        self._lock = threading.Lock()
        self._runs_by_level: dict[str, int] = {name: 0 for name in self._names}
        self._wall_time_by_level: dict[str, float] = {name: 0.0 for name in self._names}

    @classmethod
    def from_templates(
        cls,
        templates: Mapping[str, str | Path] | Sequence[str | Path],
        *,
        solver_script: str | Mapping[str, str] = "Allrun",
        output_path: str | Path,
        qoi_variables: Sequence[str] = (),
        qoi_times: list[str] | str | None = None,
        experiment_name: str = "run",
        fixed_params: Mapping[str, Mapping[str, Any]] | None = None,
        start: str | None = None,
    ) -> "MultiFidelitySimulator":
        """
        Build a MultiFidelitySimulator from case template directories.

        Parameters:
            templates (Mapping[str, str | Path] or Sequence[str | Path]):
                Template directories ordered from coarsest to finest. A sequence
                uses each directory's basename as its level name.
            solver_script (str or Mapping[str, str]): solver script name shared
                by all levels or mapped per level name.
            output_path (str or Path): parent output directory; each level writes
                into output_path / level_name.
            qoi_variables (Sequence[str]): OpenFOAM field variables to parse.
            qoi_times (list[str], str, or None): time directories to parse.
            experiment_name (str): run subdirectory prefix inside each level.
            fixed_params (Mapping[str, Mapping[str, Any]] or None): optional
                per-level fixed template parameters forwarded to each simulator.
            start (str or None): initial active level name.

        Returns:
            MultiFidelitySimulator
        """
        template_map = _normalize_templates(templates)
        root = Path(output_path)

        if fixed_params is not None:
            unknown = set(fixed_params) - set(template_map)
            if unknown:
                raise KeyError(
                    f"fixed_params contains unknown level name(s): {sorted(unknown)}"
                )
        if isinstance(solver_script, Mapping):
            unknown_scripts = set(solver_script) - set(template_map)
            if unknown_scripts:
                raise KeyError(
                    f"solver_script contains unknown level name(s): {sorted(unknown_scripts)}"
                )

        simulators: dict[str, OpenFOAMSimulator] = {}
        for name, template_dir in template_map.items():
            if isinstance(solver_script, Mapping):
                if name not in solver_script:
                    raise KeyError(f"missing solver_script for level {name!r}")
                script = solver_script[name]
            else:
                script = solver_script

            if not template_dir.exists():
                raise FileNotFoundError(
                    f"Template path for level {name!r} does not exist: {template_dir}"
                )
            script_path = template_dir / script
            if not script_path.is_file():
                raise FileNotFoundError(
                    f"Solver script for level {name!r} not found: {script_path}"
                )

            level_fixed = fixed_params.get(name) if fixed_params is not None else None
            simulators[name] = OpenFOAMSimulator(
                template_path=template_dir,
                solver_script=script,
                output_path=root / name,
                qoi_variables=list(qoi_variables),
                qoi_times=qoi_times,
                experiment_name=experiment_name,
                fixed_params=dict(level_fixed) if level_fixed is not None else None,
            )

        return cls(simulators, start=start)

    @property
    def level_names(self) -> tuple[str, ...]:
        """Ordered names of all fidelity levels."""
        return self._names

    @property
    def level_index(self) -> int:
        """Zero-based index of the active fidelity level."""
        return self._index

    @property
    def current_level(self) -> str:
        """Name of the currently active fidelity level."""
        return self._names[self._index]

    @property
    def current_simulator(self) -> Any:
        """Simulator instance for the currently active fidelity level."""
        return self._levels[self.current_level]

    @property
    def is_finest(self) -> bool:
        """True when the active level is the last level in the hierarchy."""
        return self._index == len(self._names) - 1

    @property
    def template_path(self) -> Path:
        """Template path of the active fidelity level."""
        return self.current_simulator.template_path

    @property
    def solver_script(self) -> str:
        """Solver script of the active fidelity level."""
        return self.current_simulator.solver_script

    @property
    def output_path(self) -> Path:
        """Output directory of the active fidelity level."""
        return self.current_simulator.output_path

    @property
    def qoi_variables(self) -> list[str]:
        """QoI variables configured on the active fidelity level."""
        return self.current_simulator.qoi_variables

    @property
    def qoi_times(self) -> list[str] | str | None:
        """QoI times configured on the active fidelity level."""
        return self.current_simulator.qoi_times

    @property
    def fixed_params(self) -> dict[str, Any]:
        """Fixed template parameters of the active fidelity level."""
        return dict(getattr(self.current_simulator, "fixed_params", {}))

    @property
    def runs_by_level(self) -> dict[str, int]:
        """Number of simulation runs recorded on each fidelity level."""
        with self._lock:
            return dict(self._runs_by_level)

    @property
    def wall_time_by_level(self) -> dict[str, float]:
        """Accumulated wall-clock seconds spent running each fidelity level."""
        with self._lock:
            return dict(self._wall_time_by_level)

    @property
    def run_count(self) -> int:
        """Total number of simulation runs recorded across all levels."""
        with self._lock:
            return sum(self._runs_by_level.values())

    def promote(self) -> str:
        """
        Advance to the next finer fidelity level.

        Returns:
            str: the newly active level name.
        """
        if self.is_finest:
            raise IndexError(f"already at the finest level {self.current_level!r}")
        self._index += 1
        return self.current_level

    def demote(self) -> str:
        """
        Step back to the previous coarser fidelity level.

        Returns:
            str: the newly active level name.
        """
        if self._index == 0:
            raise IndexError(f"already at the coarsest level {self.current_level!r}")
        self._index -= 1
        return self.current_level

    def set_level(self, name: str) -> str:
        """
        Switch the active fidelity level to name.

        Parameters:
            name (str): target level name.

        Returns:
            str: the active level name.
        """
        if name not in self._levels:
            raise KeyError(
                f"unknown level {name!r}; available levels: {list(self._names)}"
            )
        self._index = self._names.index(name)
        return name

    @contextmanager
    def using(self, name: str) -> Iterator[Any]:
        """
        Temporarily activate level name and restore the previous level on exit.

        Parameters:
            name (str): level name to activate inside the context block.

        Yields:
            The simulator for level name.
        """
        previous = self._index
        self.set_level(name)
        try:
            yield self._levels[name]
        finally:
            self._index = previous

    def record_run(self, seconds: float = 0.0, *, level: str | None = None) -> None:
        """
        Credit one external simulation execution to level (or the active level).

        Parameters:
            seconds (float): wall-clock duration of the run in seconds.
            level (str or None): level name to credit. None uses current_level.
        """
        target = self.current_level if level is None else level
        if target not in self._levels:
            raise KeyError(
                f"unknown level {target!r}; available levels: {list(self._names)}"
            )
        with self._lock:
            self._runs_by_level[target] += 1
            self._wall_time_by_level[target] += float(seconds)

    def run(
        self,
        params: dict[str, Any],
        step: int | None = None,
        verbose: bool = False,
        cleanup: bool = False,
        **kwargs: Any,
    ) -> xr.Dataset:
        """
        Execute one simulation on the currently active level.

        Parameters:
            params (dict): parameter values keyed as 'folder__filename__paramname'.
            step (int or None): optional explicit run index.
            verbose (bool): forward verbose output to the underlying simulator.
            cleanup (bool): delete the run directory after parsing results.
            **kwargs: additional keyword arguments forwarded to the active simulator.

        Returns:
            xr.Dataset with attrs['level'] set to the active level name.
        """
        level = self.current_level
        sim = self._levels[level]
        start = time.perf_counter()
        dataset = sim.run(
            params,
            step=step,
            verbose=verbose,
            cleanup=cleanup,
            **kwargs,
        )
        self.record_run(time.perf_counter() - start, level=level)
        return _tag_level(dataset, level)

    def run_batch(
        self,
        params_list: list[dict[str, Any]],
        n_jobs: int = -1,
        verbose: bool = False,
        cleanup: bool = False,
        **kwargs: Any,
    ) -> list[xr.Dataset]:
        """
        Execute a batch of simulations in parallel on the currently active level.

        Parameters:
            params_list (list[dict]): parameter dictionaries for each run.
            n_jobs (int): number of parallel workers (-1 uses all CPUs).
            verbose (bool): forward verbose output to the underlying simulator.
            cleanup (bool): delete run directories after parsing results.
            **kwargs: additional keyword arguments forwarded to the active simulator.

        Returns:
            list[xr.Dataset] with attrs['level'] set to the active level name.
        """
        level = self.current_level
        sim = self._levels[level]
        start = time.perf_counter()
        datasets = sim.run_batch(
            params_list,
            n_jobs=n_jobs,
            verbose=verbose,
            cleanup=cleanup,
            **kwargs,
        )
        elapsed = time.perf_counter() - start
        with self._lock:
            self._runs_by_level[level] += len(datasets)
            self._wall_time_by_level[level] += elapsed
        return [_tag_level(ds, level) for ds in datasets]

    def as_objective(
        self,
        metric_fn: Callable[[xr.Dataset], float],
        param_keys: list[str],
    ) -> Callable[[np.ndarray], float]:
        """
        Wrap the active level as a scalar objective function.

        Parameters:
            metric_fn (callable): maps a simulation xr.Dataset to a float.
            param_keys (list[str]): parameter keys matching the input array order.

        Returns:
            callable mapping a 1D parameter array to a scalar float.
        """
        return partial(_evaluate_objective, self, metric_fn, list(param_keys))

    def as_residual(
        self,
        residual_fn: Callable[[xr.Dataset], np.ndarray],
        param_keys: list[str],
    ) -> Callable[[np.ndarray], np.ndarray]:
        """
        Wrap the active level as a vector residual function.

        Parameters:
            residual_fn (callable): maps a simulation xr.Dataset to a 1D array.
            param_keys (list[str]): parameter keys matching the input array order.

        Returns:
            callable mapping a 1D parameter array to a numpy residual array.
        """
        return partial(_evaluate_residual, self, residual_fn, list(param_keys))

    def reset(self) -> None:
        """Reset recorded counters and all underlying simulators, keeping current_level."""
        with self._lock:
            for name in self._names:
                self._runs_by_level[name] = 0
                self._wall_time_by_level[name] = 0.0
        for sim in self._levels.values():
            if hasattr(sim, "reset"):
                sim.reset()

    def __len__(self) -> int:
        return len(self._names)

    def __contains__(self, name: object) -> bool:
        return name in self._levels

    def __getitem__(self, name: str) -> Any:
        return self._levels[name]

    def __iter__(self) -> Iterator[str]:
        """Yield level names from the current level to the finest, activating each."""
        for index in range(self._index, len(self._names)):
            self._index = index
            yield self._names[index]

    def __repr__(self) -> str:
        return (
            f"MultiFidelitySimulator("
            f"levels={list(self._names)!r}, "
            f"current={self.current_level!r}, "
            f"runs={self.runs_by_level!r})"
        )
