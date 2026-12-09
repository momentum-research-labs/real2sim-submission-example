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
    """Absolute joint targets in episode order (radians or metres) and gripper closure."""

    joint_position: Sequence[float]
    gripper_close: float


@dataclass(frozen=True)
class Observation:
    """The policy sees simulated RGB cameras and measured robot proprioception."""

    images: Mapping[str, np.ndarray]
    joint_position: Sequence[float]
    gripper_close: float


class Simulation(Protocol):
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
