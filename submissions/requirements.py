"""What a pipeline needs to run: read from the [tool.real2sim] table of its pyproject.toml.

The submitter declares these needs. The benchmark runs the build on the declared base, with the
submission's code and its locked dependencies installed, and decides whether to grant the rest: it maps the compute request to its own
hardware, supplies only the secrets it agrees to, and may cap the time limit or refuse the submission.
"""
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
import re
import tomllib

_IMPORT_PATH = re.compile(r"[A-Za-z_][\w]*(\.[A-Za-z_][\w]*)*:[A-Za-z_][\w]*")
_SECRET = re.compile(r"[A-Z_][A-Z0-9_]*")
_FIELDS = {"pipeline", "base", "timeout_seconds", "network", "secrets", "compute"}
_COMPUTE_FIELDS = {"gpu", "gpu_memory_gb", "graphics"}


class Base(StrEnum):
    """The images a submission can run on. Each has Python 3.12 on Linux x86_64."""

    CPU = "cpu-python3.12"
    CUDA12 = "cuda12-python3.12"
    #: The CUDA base and a GPU renderer's system libraries (Vulkan, GLVND, X11), for RoboSimStudio,
    #: which the submission locks and ships like any dependency. Needs compute.gpu = true.
    ROBOSIMSTUDIO = "robosimstudio-python3.12"


@dataclass(frozen=True, slots=True)
class Compute:
    """Hardware the build needs. With gpu false the build runs on CPU only.

    graphics asks for the GPU's graphics stack (Vulkan, EGL, OptiX) inside the job's container, as
    ray-traced renderers need. It needs gpu true, and a GPU with ray-tracing cores, which limits how
    much GPU memory the benchmark can grant with it."""

    gpu: bool = False
    gpu_memory_gb: int | None = None
    graphics: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.gpu, bool):
            raise ValueError("compute.gpu must be true or false")
        if not isinstance(self.graphics, bool):
            raise ValueError("compute.graphics must be true or false")
        if self.graphics and not self.gpu:
            raise ValueError("compute.graphics needs compute.gpu = true")
        if self.gpu_memory_gb is not None:
            if not self.gpu:
                raise ValueError("compute.gpu_memory_gb needs compute.gpu = true")
            if type(self.gpu_memory_gb) is not int or self.gpu_memory_gb <= 0:
                raise ValueError("compute.gpu_memory_gb must be a positive whole number of gigabytes")


@dataclass(frozen=True, slots=True)
class PipelineRequirements:
    """A pipeline's declared needs. Every build of the pipeline runs with these."""

    pipeline: str
    base: Base
    timeout_seconds: int
    network: bool = False
    secrets: tuple[str, ...] = ()
    compute: Compute = Compute()

    def __post_init__(self) -> None:
        if not isinstance(self.pipeline, str) or not _IMPORT_PATH.fullmatch(self.pipeline):
            raise ValueError("pipeline must be an import path such as my_submission.pipeline:MyPipeline")
        if not isinstance(self.base, Base):
            raise ValueError(f"base must be one of: {', '.join(base.value for base in Base)}")
        if type(self.timeout_seconds) is not int or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a positive whole number")
        if not isinstance(self.network, bool):
            raise ValueError("network must be true or false")
        if (not isinstance(self.secrets, tuple)
                or not all(isinstance(name, str) and _SECRET.fullmatch(name) for name in self.secrets)):
            raise ValueError("secrets must be environment variable names such as OPENAI_API_KEY")
        if len(set(self.secrets)) != len(self.secrets):
            raise ValueError("secrets must not repeat a name")
        if not isinstance(self.compute, Compute):
            raise ValueError("compute must be a Compute")
        if self.compute.gpu and self.base not in (Base.CUDA12, Base.ROBOSIMSTUDIO):
            raise ValueError(f"compute.gpu = true needs base = \"{Base.CUDA12.value}\" "
                             f"or \"{Base.ROBOSIMSTUDIO.value}\"")
        if self.base == Base.ROBOSIMSTUDIO and not self.compute.gpu:
            raise ValueError(f"base = \"{Base.ROBOSIMSTUDIO.value}\" needs compute.gpu = true")

    @classmethod
    def from_table(cls, table: dict) -> "PipelineRequirements":
        """Check a parsed [tool.real2sim] table and build the requirements from it."""
        unknown = set(table) - _FIELDS
        if unknown:
            raise ValueError(f"unknown [tool.real2sim] keys: {', '.join(sorted(unknown))}")
        missing = {"pipeline", "base", "timeout_seconds"} - set(table)
        if missing:
            raise ValueError(f"[tool.real2sim] is missing: {', '.join(sorted(missing))}")
        compute = table.get("compute", {})
        if not isinstance(compute, dict):
            raise ValueError("[tool.real2sim.compute] must be a table")
        unknown = set(compute) - _COMPUTE_FIELDS
        if unknown:
            raise ValueError(f"unknown [tool.real2sim.compute] keys: {', '.join(sorted(unknown))}")
        secrets = table.get("secrets", [])
        if not isinstance(secrets, list):
            raise ValueError("secrets must be a list of environment variable names")
        if table["base"] not in {base.value for base in Base}:
            raise ValueError(f"base must be one of: {', '.join(base.value for base in Base)}")
        return cls(pipeline=table["pipeline"], base=Base(table["base"]),
                   timeout_seconds=table["timeout_seconds"], network=table.get("network", False),
                   secrets=tuple(secrets), compute=Compute(**compute))


def load_requirements(pyproject: Path) -> PipelineRequirements:
    """Read and check the [tool.real2sim] table of a submission's pyproject.toml."""
    with pyproject.open("rb") as file:
        document = tomllib.load(file)
    table = document.get("tool", {}).get("real2sim")
    if not isinstance(table, dict):
        raise ValueError(f"{pyproject} has no [tool.real2sim] table")
    return PipelineRequirements.from_table(table)
