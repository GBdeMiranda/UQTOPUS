"""
Training Across Fidelity Levels

One PPO model trained on a sequence of levels of rising fidelity, such as one
case on meshes from coarse to fine. The model moves on to the next level after
a fixed number of iterations, or earlier once its score stops changing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

from .runner import ClosedLoopRunner

if TYPE_CHECKING:
    from .algos import PPO


@dataclass(frozen=True)
class Level:
    """
    One fidelity level.

    Parameters:
        name (str): label of the level in the history, e.g. 'coarse'.
        runner (ClosedLoopRunner): runs the episodes of the level, under the
            same spec as the model.
        iterations (int): most training iterations at the level.
        n_episodes (int or None): episodes per iteration at the level. None
            keeps the model's.
    """

    name: str
    runner: ClosedLoopRunner
    iterations: int
    n_episodes: int | None = None


Score = Callable[["PPO", Level], float]
Hook = Callable[["PPO", Level], None]


def validation_return(
    model: PPO,
    level: Level,
    *,
    samples: Sequence[dict[str, Any]],
    n_jobs: int = 1,
) -> float:
    """
    Mean return of the model's current policy, deterministic, on the runner of
    level, one episode per sample. Bind samples with functools.partial to use
    it as the score of train_levels.

    Parameters:
        model (PPO): the model whose policy is exported and run.
        level (Level): the level whose runner runs the episodes.
        samples (sequence of dict): the values of each episode, as given to
            ClosedLoopRunner.collect.
        n_jobs (int): how many episodes run at once.

    Returns:
        float
    """
    artifact = model.export_current_policy(
        Path(model.export_dir) / f"validation{len(model.artifacts):04d}.onnx"
    )
    rollout = level.runner.collect(
        artifact,
        n_episodes=len(samples),
        samples=samples,
        n_jobs=n_jobs,
        deterministic=True,
    )
    return float(rollout.returns.mean())


def train_levels(
    model: PPO,
    levels: Sequence[Level],
    *,
    score: Score | None = None,
    every: int = 5,
    tolerance: float | None = None,
    save: str | Path | None = None,
    on_iteration: Hook | None = None,
) -> list[dict[str, Any]]:
    """
    Train model on each level in turn, from the first, one iteration at a time
    on the runner of the level.

    Parameters:
        model (PPO): the model. The levels it already finished, and the
            iterations it already ran on the current one, are read from
            model.level_history, so a model saved here and loaded again
            resumes where it stopped.
        levels (sequence of Level): from the lowest fidelity to the highest.
        score (callable or None): score(model, level) -> float, taken on
            entering each level and every `every` iterations at it, e.g.
            validation_return bound to fixed validation samples.
        every (int): iterations between two scores at a level.
        tolerance (float or None): the model leaves a level once two
            consecutive scores there differ by less than tolerance. None leaves
            only after the iterations of the level.
        save (str or Path or None): where the model is saved after every
            iteration and on leaving each level.
        on_iteration (callable or None): on_iteration(model, level), called
            after every iteration, e.g. to write a log row.

    Returns:
        list of dict: model.level_history. Each entry names its level and its
        event: 'enter' with the score on entering, 'iteration' with the index
        of the iteration's policy, its wall time in seconds and its score when
        one was taken, and 'done' with the reason for leaving, 'iterations' or
        'converged'.
    """
    if not hasattr(model, "level_history"):
        model.level_history = []
    history = model.level_history
    for level in levels:
        if level.runner.spec.hash != model.policy_spec.hash:
            raise ValueError(
                f"level {level.name} runs contract {level.runner.spec.hash} but the "
                f"model implements {model.policy_spec.hash}"
            )
    for level in levels:
        past = [entry for entry in history if entry["level"] == level.name]
        if any(entry["event"] == "done" for entry in past):
            continue
        model.runner = level.runner
        if level.n_episodes is not None:
            model.n_episodes = level.n_episodes
        scores = [entry["score"] for entry in past if entry.get("score") is not None]
        if not past and score is not None:
            scores.append(score(model, level))
            history.append({"level": level.name, "event": "enter", "score": scores[-1]})
        done = sum(entry["event"] == "iteration" for entry in past)
        reason = "iterations"
        while done < level.iterations:
            start = time.perf_counter()
            model.learn(total_timesteps=1, reset_num_timesteps=False)
            done += 1
            entry = {
                "level": level.name,
                "event": "iteration",
                "iteration": len(model.artifacts) - 1,
                "seconds": time.perf_counter() - start,
            }
            if score is not None and done % every == 0:
                entry["score"] = score(model, level)
                scores.append(entry["score"])
            history.append(entry)
            if on_iteration is not None:
                on_iteration(model, level)
            if save is not None:
                model.save(save)
            if (
                tolerance is not None
                and "score" in entry
                and len(scores) > 1
                and abs(scores[-1] - scores[-2]) < tolerance
            ):
                reason = "converged"
                break
        history.append({"level": level.name, "event": "done", "reason": reason})
        if save is not None:
            model.save(save)
    return history
