"""The developer interface for a Real2Sim construction pipeline and its evaluator."""
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from .pipeline import PipelineInput, PipelineOutput, Real2SimPipeline, SceneFormat
from .requirements import Base, Compute, PipelineRequirements, load_requirements


@dataclass(frozen=True)
class Action:
    """Absolute joint targets (radians or metres), in the order of ``Simulation.joints``, and
    gripper closure.

    ``joint_position`` may be shorter than ``joints``: it then sets the first joints only, such as
    the recorded ones, and every joint after it holds its last target."""

    joint_position: Sequence[float]
    gripper_close: float


@dataclass(frozen=True)
class Observation:
    """The policy sees simulated RGB cameras, each (height, width, 3) uint8 by its camera's name,
    and measured robot proprioception: one position per ``Simulation.joints``, in that order."""

    images: Mapping[str, np.ndarray]
    joint_position: Sequence[float]
    gripper_close: float


class Simulation(Protocol):
    """A built scene, opened. Every scene format opens as one, and the benchmark reaches a scene
    only through it."""

    @property
    def joints(self) -> Sequence[str]:
        """The joints the simulation drives, by name: the episode's recorded joints first, in
        episode order, then any of the robot's other joints. Never ``gripper_close``."""
        ...

    @property
    def time_s(self) -> float: ...
    def observe(self) -> Observation: ...
    def step(self, action: Action, dt_s: float) -> None: ...
    def scoring_state(self) -> dict:
        """Return JSON-serializable physical state for the task evaluator."""
        ...


@runtime_checkable
class SceneAdapter(Protocol):
    """An implementation returning SceneFormat.ADAPTER also opens its saved scene."""

    def open_scene(self, entrypoint: Path) -> AbstractContextManager[Simulation]: ...


@dataclass(frozen=True)
class Task:
    """Returned by the evaluator's load_task(episode), separately from the submission."""

    source_success: bool
    policy_decisions: int
    policy: Callable[[Observation, str], Action]
    measure: Callable[[list[dict]], dict]


def open_output(output: PipelineOutput, output_dir: Path,
                pipeline: object | None = None) -> AbstractContextManager[Simulation]:
    """Open a built scene as a ``Simulation``, whatever its format: ``MJCF`` with
    ``MujocoSimulation`` (needs this package's ``mujoco`` extra), ``ROBOSIMSTUDIO`` with
    ``RoboSimStudioSimulation`` (needs RoboSimStudio, which the submission installs), ``ADAPTER`` with the pipeline's
    own ``open_scene``. Raises ``ValueError`` for a format that does not open this way."""
    entrypoint = output.resolve(output_dir)
    if output.format == SceneFormat.MJCF:
        from .mjcf import open_mjcf

        return open_mjcf(entrypoint)
    if output.format == SceneFormat.ROBOSIMSTUDIO:
        from .robosimstudio import open_robosimstudio

        return open_robosimstudio(entrypoint)
    if output.format == SceneFormat.ADAPTER:
        if not isinstance(pipeline, SceneAdapter):
            raise ValueError("an adapter scene is opened by the pipeline that built it, which must "
                             "define open_scene(entrypoint)")
        return pipeline.open_scene(entrypoint)
    raise ValueError(f"{output.format.value!r} scenes do not open as a Simulation")
