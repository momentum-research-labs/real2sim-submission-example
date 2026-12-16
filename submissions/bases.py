"""The bases a submission runs on: what each one is, and the rules every job follows.

This is the contract between a submission and the benchmark's runner. The runner starts each job
from the base's ``image``, runs its ``setup``, then installs the submission's zip with
:data:`INSTALL`. ``python -m submissions.check`` does the same on your machine, so a zip that
passes it installs and imports the same way in a job.

A base holds only what pip cannot install: the operating system, Python 3.12 with ``venv``, and
the system libraries a renderer needs. Everything else, a simulator included, is a dependency the
submission locks and ships as wheels.
"""
from dataclasses import dataclass

from .requirements import Base

#: The wheel platforms a base accepts: CPython 3.12, glibc Linux, x86_64. Every base has glibc 2.36
#: or newer, so ``manylinux_2_35`` and older wheels install. pip takes only the platform tags it is
#: given, not the older ones a tag implies, so each is named (``jiter``, which ``openai`` needs,
#: ships only ``manylinux_2_17``; ``ovrtx`` ships only ``manylinux_2_35``).
MANYLINUX = tuple(f"manylinux_2_{minor}_x86_64" for minor in range(35, 16, -1)) + ("manylinux2014_x86_64",)

#: The indexes a lock's packages may come from. PyPI is pip's default; each extra one is named here.
#: Packaging downloads only wheels, and only files whose hash the lock lists, so a package of the
#: same name on another index is never taken in its place.
INDEXES = {
    # ovrtx, the OVRTX renderer (RoboSimStudio's rtx extra). PyPI has a same-named source archive.
    "nvidia": "https://pypi.nvidia.com",
}

#: The job's install of the submission's zip, unpacked at ``/submission``, into a new ``/venv``:
#: exactly the wheels ``requirements.txt`` lists, each checked against its hashes, offline, with
#: nothing resolved beyond the list; then a check that every installed package's dependencies are
#: there.
INSTALL = (
    "python3 -m venv /venv\n"
    "/venv/bin/pip install --no-cache-dir -q --no-index --no-deps --require-hashes \\\n"
    "  --find-links /submission/wheels -r /submission/requirements.txt\n"
    "/venv/bin/pip check\n"
)

#: Limits on a submission zip: entries, and bytes once unpacked.
MAX_ENTRIES = 10_000
MAX_UNPACKED_BYTES = 16 << 30
#: The longest a job may run; a longer ``timeout_seconds`` is lowered to this.
MAX_TIMEOUT_SECONDS = 4 * 3600

#: Mesa's OpenGL through EGL, which MuJoCo renders with when ``MUJOCO_GL=egl`` (the runner sets it).
#: Without the GPU's graphics in the container, Mesa renders on the CPU.
OPENGL_PACKAGES = "libegl1 libegl-mesa0 libgl1 libopengl0 libgl1-mesa-dri"
#: The loaders and X client libraries a GPU renderer opens (Vulkan, GLVND, X11 for windowing
#: libraries that load it whether or not they draw). With ``compute.graphics`` the host's NVIDIA
#: driver supplies the implementations, mounted by the NVIDIA container toolkit.
GRAPHICS_PACKAGES = ("libvulkan1 libglvnd0 libglx0 libglu1-mesa libglib2.0-0t64 libgomp1 "
                     "libx11-6 libxext6 libxrender1 libxi6 libxrandr2 libxcursor1 libxinerama1 "
                     "libxfixes3 libxkbcommon0 libxcb1 libsm6 libice6 libfontconfig1 libfreetype6")
#: The Vulkan and EGL manifests that point the loaders at the driver's libraries, by soname, written
#: unless the container toolkit has mounted its own.
NVIDIA_MANIFESTS = (
    "mkdir -p /etc/vulkan/icd.d /usr/share/glvnd/egl_vendor.d\n"
    "[ -e /etc/vulkan/icd.d/nvidia_icd.json ] || echo '{\"file_format_version\": \"1.0.1\", "
    "\"ICD\": {\"library_path\": \"libGLX_nvidia.so.0\", \"api_version\": \"1.3.0\"}}' "
    "> /etc/vulkan/icd.d/nvidia_icd.json\n"
    "[ -e /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] || echo '{\"file_format_version\": \"1.0.0\", "
    "\"ICD\": {\"library_path\": \"libEGL_nvidia.so.0\"}}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json"
)


#: How many times a base's setup tries apt (update, then install) before it gives up, and the
#: seconds between tries. An Ubuntu mirror part-way through a sync fails an update for a minute or
#: two ("File has unexpected size … Mirror sync in progress?"), and one package that fails to
#: download fails an install; either used to leave the job without python3 and fail it later, on a
#: line that named neither apt nor the mirror.
APT_ATTEMPTS = 5
APT_WAIT_SECONDS = 20


def _apt(packages: str, *, attempts: int = APT_ATTEMPTS, wait_seconds: int = APT_WAIT_SECONDS) -> str:
    """Shell that installs ``packages`` with apt. Each try runs ``apt-get update`` and then the
    install, so a retried install reads fresh package lists. If every try fails, the script ends
    with a message naming the step that failed last, whether or not it runs under ``set -e``
    (which an ``a && b`` list would slip past)."""
    return (
        f"for attempt in $(seq 1 {attempts}); do\n"
        "  step=update\n"
        "  if apt-get -o Acquire::Retries=3 update -qq; then\n"
        "    step=install\n"
        "    DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=3 install -y -qq "
        f"--no-install-recommends {packages} > /dev/null && break\n"
        "  fi\n"
        f"  if [ \"$attempt\" -eq {attempts} ]; then\n"
        f"    echo \"apt-get $step failed {attempts} times; the base's packages are not installed\" >&2\n"
        "    exit 1\n"
        "  fi\n"
        f"  echo \"apt-get $step failed (attempt $attempt of {attempts}); retrying in {wait_seconds} s\" >&2\n"
        f"  sleep {wait_seconds}\n"
        "done")


@dataclass(frozen=True)
class BaseImage:
    """One base: a public image pinned by digest, and the shell that readies it."""

    image: str
    setup: str     # leaves python3 (3.12) with venv, and the base's system libraries
    system: str    # what the image is, for people
    gpu: str       # what it offers a GPU job, for people


_CUDA_IMAGE = ("nvidia/cuda:12.8.1-runtime-ubuntu24.04"
               "@sha256:ebef3c171eeef0298e4eb2e4be843105edf3b8b0ac45e0b43acee358e8046867")

BASES: dict[Base, BaseImage] = {
    Base.CPU: BaseImage(
        image=("python:3.12-slim-bookworm"
               "@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64"),
        setup=_apt(OPENGL_PACKAGES),
        system="Debian 12 (glibc 2.36), Python 3.12, Mesa OpenGL through EGL",
        gpu="none in the container; the job still runs on the smallest GPU machine"),
    # Ubuntu 24.04's python3 is 3.12; the CUDA runtime image ships without it.
    Base.CUDA12: BaseImage(
        image=_CUDA_IMAGE,
        setup=_apt(f"python3 python3-venv {OPENGL_PACKAGES}"),
        system="Ubuntu 24.04 (glibc 2.39), Python 3.12, CUDA 12.8 runtime, Mesa OpenGL through EGL",
        gpu="CUDA through the host's NVIDIA driver (one new enough for CUDA 12.8)"),
    # The CUDA base and a GPU renderer's system libraries. RoboSimStudio itself, OVRTX included, is
    # a dependency the submission locks.
    Base.ROBOSIMSTUDIO: BaseImage(
        image=_CUDA_IMAGE,
        setup=f"{_apt(f'python3 python3-venv {OPENGL_PACKAGES} {GRAPHICS_PACKAGES}')}\n{NVIDIA_MANIFESTS}",
        system=("Ubuntu 24.04 (glibc 2.39), Python 3.12, CUDA 12.8 runtime, Vulkan and GLVND loaders "
                "and X11 client libraries"),
        gpu=("CUDA, and with compute.graphics the host driver's Vulkan, EGL and OptiX (RTX) "
             "libraries, on a GPU with ray-tracing cores (T4, L4, A10G, L40S)")),
}
