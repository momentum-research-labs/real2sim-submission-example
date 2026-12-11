"""Public construction interface shared by the benchmark and external submissions."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


@dataclass(frozen=True, slots=True)
class PipelineInput:
    """Read-only source episode and optional robot description."""

    episode: Path
    robot_urdf: Path | None = None


class SceneFormat(StrEnum):
    """Format the evaluator uses to reopen the scene entry point."""

    PANDA10 = "panda10"
    MJCF = "mjcf"
    ADAPTER = "adapter"
    ROBOSIMSTUDIO = "robosimstudio"


@dataclass(frozen=True, slots=True)
class PipelineOutput:
    """Runnable scene entry point relative to the supplied output directory."""

    format: SceneFormat
    entrypoint: Path

    def __post_init__(self) -> None:
        if not isinstance(self.format, SceneFormat):
            raise ValueError("the pipeline output must declare a SceneFormat")
        if (not isinstance(self.entrypoint, Path) or self.entrypoint.is_absolute()
                or ".." in self.entrypoint.parts):
            raise ValueError("the scene entry point must be a relative path inside the output directory")

    def resolve(self, output_dir: Path) -> Path:
        """Locate the returned scene after a build or after moving the whole output directory."""
        path = output_dir / self.entrypoint
        if not path.resolve().is_relative_to(output_dir.resolve()):
            raise ValueError("the scene entry point resolves outside the output directory")
        if not path.exists() or (self.format != SceneFormat.ADAPTER and not path.is_file()):
            raise ValueError(f"missing {self.format.value} scene entry point: {self.entrypoint}")
        return path


class Real2SimPipeline(ABC):
    """Implement build to turn an episode into a simulation the benchmark can reopen."""

    @abstractmethod
    def build(self, inputs: PipelineInput, output_dir: Path) -> PipelineOutput:
        """Read the episode and optional URDF, write under the empty output_dir, and return the scene."""
        ...
