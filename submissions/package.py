"""Turn a submission's source folder into the zip the benchmark's runner installs, and check a zip.

    python -m submissions.package --project ./my-submission --out submission.zip

The benchmark packages every submission with this module, after reading its source; you can run it
yourself, then ``python -m submissions.check submission.zip`` to install and import the zip the way a
job does. The folder (the README's "Send your project")::

    pyproject.toml     [project] name, version and dependencies, and the [tool.real2sim] table
    requirements.lock  every dependency pinned with ==, with its hashes, for Linux x86_64 and Python 3.12
    src/<package>/     the source of the package the pipeline's import path names (or <package>/)

The zip::

    pyproject.toml     the same file
    requirements.txt   what the job installs: the project and every dependency, each pinned with ==
                       and the sha256 of its wheel
    built.json         each dependency built here: its source (a git commit, or a source archive's
                       sha256), its wheel's sha256, and whether that wheel holds compiled code
    wheels/            the project's own wheel and a wheel for every dependency

- The project's own wheel is written here from its source files. No build backend runs and no
  ``setup.py`` is allowed, so packaging runs none of the project's code. The package must be pure
  Python: compiled files (``.so``, ``.pyd``, ``.dylib``, ``.dll``) are refused.
- Every dependency is downloaded by pip exactly as the lock pins it, from PyPI or an index in
  :data:`submissions.bases.INDEXES`, as a Linux x86_64 wheel for CPython 3.12, and checked against
  the lock's hashes. A dependency with no such wheel is built from the source archive the lock
  pins by hash (below).
- A dependency may come from a public git repository, pinned to a full 40-character commit
  (``name @ git+https://host/repo.git@<commit>``, as ``uv pip compile`` writes it; no branch, tag,
  short commit or credentials). Packaging clones it and checks out that commit.
- Every dependency built from source, from git or from a source archive, is built in a ``manylinux``
  container (:data:`BUILDER`, the bases' platform) with its network off, by its own build backend,
  whose wheels are fetched first. A compiled wheel is repaired to the ``manylinux_2_28`` tag. A
  package that builds with CUDA's toolchain is refused. ``built.json`` records what was built.
- This interface may also be locked as its GitHub source archive at a commit, checked against its
  hash and built into a wheel.

Packaging needs pip, git, Docker (for anything built from source) and the internet; installing the
zip needs none of them.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .bases import INDEXES, MANYLINUX, MAX_ENTRIES, MAX_UNPACKED_BYTES
from .requirements import PipelineRequirements

LOCK = "requirements.lock"
PYPROJECT = "pyproject.toml"
REQUIREMENTS = "requirements.txt"
WHEELS = "wheels/"
INTERFACE = "real2sim-submission-example"
BUILT = "built.json"
#: Where dependencies are built from source: manylinux_2_28 x86_64, pinned by digest.
BUILDER = ("quay.io/pypa/manylinux_2_28_x86_64"
           "@sha256:a68affc83eb85ea2d53c3ae9a72166148da53633b0a0e78b09b4ada08d958f5e")
#: Signs that a source tree builds with CUDA's toolchain, which the builder does not have.
_CUDA_SIGNS = ("CUDAExtension", "nvcc", "find_package(CUDA", "enable_language(CUDA", "LANGUAGES CUDA")
#: The only source archive a lock may name: this interface, from its own repository.
INTERFACE_ARCHIVE = re.compile(
    r"https://github\.com/momentum-research-labs/real2sim-submission-example/archive/[0-9a-f]{40}\.tar\.gz")
#: A git dependency: a public https repository, with no credentials, at a full commit.
GIT_URL = re.compile(r"git\+(https://[A-Za-z0-9.-]+(?::[0-9]+)?/[A-Za-z0-9._~/-]+)@([0-9a-f]{40})")
MAX_TEXT_BYTES = 1 << 20
_PLATFORM = ("--only-binary=:all:", *(arg for tag in MANYLINUX for arg in ("--platform", tag)),
             "--python-version", "3.12", "--implementation", "cp", "--abi", "cp312")
_COMPILED = frozenset({".so", ".pyd", ".dylib", ".dll"})
_SKIPPED = frozenset({"__pycache__"})
#: A fixed time for every zip entry, so the same files give the same bytes.
_EPOCH = (1980, 1, 1, 0, 0, 0)
_PROJECT_NAME = re.compile(r"[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?")
#: One line of ``requirements.txt``. The job hands the file to pip, so it holds pins and hashes
#: only: no options, URLs or markers.
_PINNED = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]*)==[A-Za-z0-9.+!_-]+( --hash=sha256:[0-9a-f]{64})+")


class PackagingError(ValueError):
    """The project folder is not one we package; the message says what to change."""


class SubmissionError(ValueError):
    """The zip is not a submission the runner installs; the message says what to change."""


def normalized(name: str) -> str:
    """A distribution name compared the way pip compares them."""
    return re.sub(r"[-_.]+", "-", name).lower()


@dataclass(frozen=True)
class Requirement:
    """One requirement of the lock: a pinned name, the interface's archive URL, or a git repository
    at a commit; with its hashes (none for git: the commit fixes the source)."""

    name: str
    pin: str            # "==1.2.3", "@ https://…" for the interface, "@ git+https://…@<commit>"
    hashes: tuple[str, ...]

    @property
    def git(self) -> tuple[str, str] | None:
        """The repository URL and commit, for a git dependency."""
        match = GIT_URL.fullmatch(self.pin.removeprefix("@ "))
        return (match[1], match[2]) if match else None

    @property
    def line(self) -> str:
        return " ".join([f"{self.name}{' ' if self.pin.startswith('@') else ''}{self.pin}",
                         *(f"--hash={digest}" for digest in self.hashes)])


@dataclass(frozen=True)
class Project:
    """A checked project folder."""

    root: Path
    name: str
    version: str
    dependencies: tuple[str, ...]        # [project] dependencies, as written
    requirements: PipelineRequirements
    lock: tuple[Requirement, ...]
    sources: dict[str, Path]             # import path in the wheel -> file


@dataclass(frozen=True)
class Submission:
    """A checked submission zip."""

    path: Path
    sha256: str
    project: str                       # [project] name
    requirements: PipelineRequirements
    declared: dict                     # the [tool.real2sim] table as written


def _distribution(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name)


def _requirement_name(requirement: str) -> str:
    return normalized(re.split(r"[\s<>=!~;\[@(]", requirement.strip(), maxsplit=1)[0])


def read_lock(text: str) -> tuple[Requirement, ...]:
    """The lock's requirements, refusing any that is not pinned to one version with at least one
    sha256 hash, the interface's archive with its hash, or a git repository at a full commit."""
    joined = re.sub(r"\\\n", " ", text)
    requirements = []
    for number, raw in enumerate(joined.splitlines(), 1):
        line = raw.split("#", 1)[0].strip() if not raw.lstrip().startswith("#") else ""
        if not line:
            continue
        hashes = tuple(re.findall(r"--hash=(sha256:[0-9a-f]{64})", line))
        spec = re.sub(r"--hash=\S+", "", line).strip()
        if spec.startswith("-"):
            raise PackagingError(f"{LOCK} line {number}: options such as {spec.split()[0]} are not allowed")
        pinned = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9.+!_-]+)", spec)
        url = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9._-]*) @ (\S+)", spec)
        if pinned:
            requirement = Requirement(normalized(pinned[1]), f"=={pinned[2]}", hashes)
        elif url and normalized(url[1]) == INTERFACE and INTERFACE_ARCHIVE.fullmatch(url[2]):
            requirement = Requirement(INTERFACE, f"@ {url[2]}", hashes)
        elif url and GIT_URL.fullmatch(url[2]):
            requirements.append(Requirement(normalized(url[1]), f"@ {url[2]}", ()))
            continue
        elif url and url[2].startswith("git+"):
            raise PackagingError(
                f"{LOCK} line {number}: {spec!r} must be a public https repository pinned to a full "
                f"40-character commit: git+https://host/repo.git@<commit>, with no branch, tag or "
                f"credentials")
        else:
            raise PackagingError(
                f"{LOCK} line {number}: {spec!r} is not pinned with ==; the only URLs allowed are git "
                f"repositories at a commit and the interface's archive on GitHub")
        if not hashes:
            raise PackagingError(f"{LOCK} line {number}: {requirement.name} has no --hash=sha256:")
        requirements.append(requirement)
    return tuple(requirements)


def _package_sources(root: Path, package: str) -> dict[str, Path]:
    for base in (root / "src", root):
        if (base / package).is_dir():
            top = base / package
            files = {}
            for path in sorted(top.rglob("*")):
                relative = path.relative_to(base)
                if _SKIPPED & set(relative.parts) or path.suffix == ".pyc":
                    continue
                if path.is_symlink():
                    raise PackagingError(f"{relative} is a link; send the file itself")
                if path.suffix in _COMPILED:
                    raise PackagingError(f"{relative} is compiled code, which we cannot read; "
                                         "send its source, or depend on a package with Linux wheels")
                if path.is_file():
                    files[relative.as_posix()] = path
            return files
        if (base / f"{package}.py").is_file():
            return {f"{package}.py": base / f"{package}.py"}
    raise PackagingError(f"no source for {package!r}: expected src/{package}/ or {package}/")


def read_project(root: Path) -> Project:
    """Check a project folder (layout above) without running anything in it."""
    root = Path(root)
    try:
        pyproject = tomllib.loads((root / PYPROJECT).read_text())
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise PackagingError(f"{root / PYPROJECT} is unreadable: {exc}") from exc
    for name in ("setup.py", "setup.cfg"):
        if (root / name).exists():
            raise PackagingError(f"{name} is not allowed: we build the wheel from your source "
                                 "ourselves, so describe the project in pyproject.toml only")
    project = pyproject.get("project") or {}
    name, version = project.get("name"), project.get("version")
    if not isinstance(name, str) or not isinstance(version, str):
        raise PackagingError("pyproject.toml needs [project] name and version")
    dependencies = project.get("dependencies") or []
    table = pyproject.get("tool", {}).get("real2sim")
    if not isinstance(table, dict):
        raise PackagingError("pyproject.toml has no [tool.real2sim] table")
    try:
        requirements = PipelineRequirements.from_table(table)
    except (TypeError, ValueError) as exc:
        raise PackagingError(f"[tool.real2sim]: {exc}") from exc
    try:
        lock = read_lock((root / LOCK).read_text())
    except OSError as exc:
        raise PackagingError(f"{LOCK} is missing: pin every dependency with its hashes "
                             "(the README shows the command)") from exc
    locked = {requirement.name for requirement in lock}
    unlocked = sorted({_requirement_name(item) for item in dependencies} - locked)
    if unlocked:
        raise PackagingError(f"{LOCK} does not pin {', '.join(unlocked)}; refresh it from pyproject.toml")
    package = requirements.pipeline.split(":", 1)[0].split(".", 1)[0]
    return Project(root=root, name=name, version=version, dependencies=tuple(dependencies),
                   requirements=requirements, lock=lock, sources=_package_sources(root, package))


def _record_hash(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def _zip_bytes(files: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=_EPOCH)
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, files[name])
    return out.getvalue()


def project_wheel(project: Project) -> tuple[str, bytes]:
    """The project's own pure-Python wheel: its source files plus the metadata pip reads. A
    dependency given by URL is required by name only, since the job installs from ``wheels/``
    offline. Returns its filename and bytes."""
    dist_info = f"{_distribution(project.name)}-{project.version}.dist-info"
    contents = {name: path.read_bytes() for name, path in project.sources.items()}
    requires = "".join(f"Requires-Dist: {requirement.split('@', 1)[0].strip()}\n"
                       for requirement in project.dependencies)
    contents[f"{dist_info}/METADATA"] = (
        f"Metadata-Version: 2.1\nName: {project.name}\nVersion: {project.version}\n"
        f"Requires-Python: >=3.12\n{requires}").encode()
    contents[f"{dist_info}/WHEEL"] = (
        b"Wheel-Version: 1.0\nGenerator: submissions.package\n"
        b"Root-Is-Purelib: true\nTag: py3-none-any\n")
    record = "".join(f"{name},{_record_hash(data)},{len(data)}\n"
                     for name, data in sorted(contents.items()))
    contents[f"{dist_info}/RECORD"] = (record + f"{dist_info}/RECORD,,\n").encode()
    return f"{_distribution(project.name)}-{project.version}-py3-none-any.whl", _zip_bytes(contents)


def _pip() -> list[str]:
    """pip for this interpreter, else a pip run through uv."""
    if importlib.util.find_spec("pip") is not None:
        return [sys.executable, "-m", "pip"]
    return ["uvx", "--from", "pip", "pip"]


def download_locked(lock: tuple[Requirement, ...], wheels: Path) -> dict[str, dict[str, str]]:
    """Fill ``wheels`` with a wheel for every requirement of the lock, for the bases.

    - Pinned requirements: pip downloads their wheels for the bases' platforms from PyPI and
      :data:`INDEXES`, checking the lock's hashes. The lock is complete, so nothing beyond it is
      resolved (``--no-deps``).
    - A pin with no such wheel: its source archive, the one whose sha256 the lock lists.
    - Git requirements: cloned at their commit.

    Everything from source is then built in one networkless run of :data:`BUILDER`
    (:func:`build_from_source`). Returns where each built one came from, by name, for
    ``built.json``. A wheel cache (keyed by archive sha256 or commit) would plug in here, in front
    of the build."""
    pip = _pip()
    sources: dict[str, dict[str, str]] = {}
    with tempfile.TemporaryDirectory(prefix="real2sim-lock-") as temporary:
        work = Path(temporary)
        (work / "archives").mkdir()
        (work / "git").mkdir()
        pinned = [r for r in lock if r.pin.startswith("==")]
        from_source = _missing_wheels(pip, pinned, wheels, work)
        for requirement in from_source:
            archive, digest = fetch_source_archive(requirement, work / "archives")
            sources[requirement.name] = {"archive": archive.name, "archive_sha256": digest}
        for requirement in lock:
            if requirement.git:
                url, commit = requirement.git
                tree = work / "git" / requirement.name
                _git("clone", "--quiet", "--no-checkout", url, str(tree))
                _git("checkout", "--quiet", "--detach", commit, cwd=tree)
                if _git("rev-parse", "HEAD", cwd=tree) != commit:
                    raise PackagingError(f"{url} has no commit {commit}")
                sources[requirement.name] = {"git": url, "commit": commit}
        if sources:
            build_from_source(from_source, sorted(sources), work, wheels)
        for index, requirement in enumerate(r for r in lock if r.pin.startswith("@") and not r.git):
            # The interface's archive: pure Python, checked against its hash, then built.
            listed = work / f"archive-{index}.txt"
            listed.write_text(requirement.line + "\n")
            subprocess.run([*pip, "wheel", "--quiet", "--no-deps", "--require-hashes",
                            "--wheel-dir", str(wheels), "-r", str(listed)], check=True)
    return sources


_GIT_ENV = {"GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "true", "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null"}


def _git(*args: str, cwd: Path | None = None) -> str:
    """git with no credentials and no prompts, so only a public repository can be read."""
    done = subprocess.run(["git", "-c", "credential.helper=", *args], cwd=cwd, check=True,
                          capture_output=True, text=True, env={**os.environ, **_GIT_ENV})
    return done.stdout.strip()


def _missing_wheels(pip: list[str], pinned: list[Requirement], wheels: Path,
                    work: Path) -> list[Requirement]:
    """Download every pinned wheel; return the requirements that have none for the bases."""
    indexes = [arg for url in INDEXES.values() for arg in ("--extra-index-url", url)]

    def download(requirements: list[Requirement], quiet: bool) -> bool:
        listed = work / f"pins-{len(requirements)}-{requirements[0].name}.txt"
        listed.write_text("".join(f"{r.line}\n" for r in requirements))
        return subprocess.run([*pip, "download", "--quiet", "--no-deps", "--require-hashes", *indexes,
                               "--dest", str(wheels), *_PLATFORM, "-r", str(listed)],
                              capture_output=quiet, check=False).returncode == 0

    if not pinned or download(pinned, quiet=True):
        return []
    # Some pin has no wheel: find which, one at a time (pip skips the ones already downloaded).
    with ThreadPoolExecutor(max_workers=8) as pool:
        found = list(pool.map(lambda requirement: download([requirement], quiet=True), pinned))
    return [requirement for requirement, ok in zip(pinned, found, strict=True) if not ok]


def fetch_source_archive(requirement: Requirement, work: Path) -> tuple[Path, str]:
    """The source archive of a pinned requirement whose sha256 the lock lists, from PyPI or
    :data:`INDEXES` (their JSON simple API), checked. Returns its path and sha256. Fetched here
    rather than with ``pip download``, which would run the archive's build code (to read its
    metadata) with the network on."""
    hashes = {digest.removeprefix("sha256:") for digest in requirement.hashes}
    version = requirement.pin.removeprefix("==")
    for index in ("https://pypi.org/simple", *INDEXES.values()):
        request = urllib.request.Request(f"{index.rstrip('/')}/{requirement.name}/",
                                         headers={"Accept": "application/vnd.pypi.simple.v1+json"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                files = json.load(response).get("files", [])
        except (OSError, ValueError):
            continue
        for file in files:
            digest = (file.get("hashes") or {}).get("sha256")
            if digest in hashes and file["filename"].endswith((".tar.gz", ".zip")):
                with urllib.request.urlopen(urllib.parse.urljoin(index + "/", file["url"]), timeout=300) as r:
                    data = r.read()
                if hashlib.sha256(data).hexdigest() != digest:
                    raise PackagingError(f"{file['filename']} does not match its hash in {LOCK}")
                work.mkdir(parents=True, exist_ok=True)
                (work / file["filename"]).write_bytes(data)
                return work / file["filename"], digest
    raise PackagingError(f"{requirement.name}=={version} has no Linux x86_64 wheel for CPython 3.12 "
                         f"and no source archive with a hash {LOCK} lists, on PyPI or "
                         f"{', '.join(INDEXES)}'s index")


def _source_texts(source: Path) -> dict[str, str]:
    """The source tree's file names, with the text of its build files, from a folder or archive."""
    build_files = {"setup.py", "pyproject.toml", "CMakeLists.txt", "setup.cfg", "meson.build"}
    texts: dict[str, str] = {}
    if source.is_dir():
        for path in source.rglob("*"):
            if ".git" in path.parts or not path.is_file():
                continue
            texts[path.name] = path.read_text(errors="replace") if path.name in build_files else ""
    elif source.name.endswith(".zip"):
        with zipfile.ZipFile(source) as archive:
            for name in archive.namelist():
                base = PurePosixPath(name).name
                texts[base] = archive.read(name).decode(errors="replace") if base in build_files else ""
    else:
        with tarfile.open(source) as archive:
            for member in archive.getmembers():
                base = PurePosixPath(member.name).name
                if member.isfile():
                    data = archive.extractfile(member).read() if base in build_files else b""
                    texts[base] = data.decode(errors="replace")
    return texts


def check_buildable(name: str, source: Path) -> list[str]:
    """Refuse a source tree that builds with CUDA's toolchain; return its build requirements."""
    texts = _source_texts(source)
    cuda = [file for file in texts if file.endswith((".cu", ".cuh"))]
    cuda += [file for file, text in texts.items() if any(sign in text for sign in _CUDA_SIGNS)]
    if cuda:
        raise PackagingError(f"{name} builds with CUDA's toolchain ({cuda[0]}), which packaging does "
                             "not provide; depend on a version with a Linux wheel instead")
    try:
        document = tomllib.loads(texts.get("pyproject.toml", ""))
    except tomllib.TOMLDecodeError:
        document = {}
    requires = (document.get("build-system") or {}).get("requires") or ["setuptools>=40.8.0"]
    return [*requires, "wheel"]


def _docker() -> None:
    if shutil.which("docker") is None or subprocess.run(
            ["docker", "info"], capture_output=True, check=False).returncode != 0:
        raise PackagingError("building a dependency from source needs Docker, running and able to run "
                             "linux/amd64 images; start Docker and package again")


#: Runs in :data:`BUILDER` with its network off. ``pip wheel`` builds the source archives (each
#: checked against the lock's hashes) and then the git checkouts, with its index off and the build
#: backends' wheels from ``/w/tools``; ``auditwheel repair`` copies the shared libraries a compiled
#: wheel needs into it and tags it manylinux_2_28. The wheels go back on standard output as a tar.
_BUILD = r"""set -euo pipefail
shopt -s nullglob
mkdir -p /w && tar -xf - -C /w && mkdir -p /w/built /w/final
pip=(/opt/python/cp312-cp312/bin/python -m pip wheel --no-deps --no-index --find-links /w/tools
     --wheel-dir /w/built)
if [ -s /w/archives.txt ]; then
  "${pip[@]}" --require-hashes --find-links /w/archives -r /w/archives.txt >&2
fi
trees=(/w/git/*)
if [ ${#trees[@]} -gt 0 ]; then "${pip[@]}" "${trees[@]}" >&2; fi
for wheel in /w/built/*.whl; do
  case "$wheel" in
    *-none-any.whl) cp "$wheel" /w/final/ ;;
    *) auditwheel repair --plat manylinux_2_28_x86_64 --wheel-dir /w/final "$wheel" >&2 ;;
  esac
done
tar -cf - -C /w/final .
"""


def build_from_source(archives: list[Requirement], names: list[str], work: Path, wheels: Path) -> None:
    """Build every dependency in ``work/archives`` (the source archives of ``archives``) and
    ``work/git`` in :data:`BUILDER`, network off, and put the wheels in ``wheels``. Before that, the
    rules (:func:`check_buildable`), and the build backends' wheels, fetched here for the builder's
    Python, since the build cannot fetch them."""
    requires = sorted({requirement
                       for folder in ("archives", "git") for source in sorted((work / folder).iterdir())
                       for requirement in check_buildable(source.name, source)})
    _docker()
    subprocess.run([*_pip(), "download", "--quiet", "--only-binary=:all:", *_PLATFORM,
                    "--dest", str(work / "tools"), *requires], check=True)
    (work / "archives.txt").write_text("".join(f"{r.line}\n" for r in archives))
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w") as bundle:
        for name in ("tools", "archives", "git", "archives.txt"):
            bundle.add(work / name, arcname=name)  # .git included: some build backends read it
    done = subprocess.run(["docker", "run", "--rm", "-i", "--network", "none", "--platform", "linux/amd64",
                           BUILDER, "bash", "-c", _BUILD], input=payload.getvalue(),
                          stdout=subprocess.PIPE, check=False)
    if done.returncode != 0:
        raise PackagingError(f"building {', '.join(names)} from source failed (exit {done.returncode}); "
                             "pip's output is above")
    with tarfile.open(fileobj=io.BytesIO(done.stdout)) as result:
        built = {PurePosixPath(m.name).name: result.extractfile(m).read()
                 for m in result.getmembers() if m.name.endswith(".whl")}
    for name in names:
        filename = _built_wheel(built, name)
        check_built_wheel(name, filename, built[filename])
        (wheels / filename).write_bytes(built[filename])


_WHEEL_TAG = re.compile(r"-(py3|py2\.py3)-none-any\.whl$|-(cp312-cp312|cp3\d+-abi3|py3-none)-"
                        r"(manylinux_2_(1[7-9]|2\d|3[0-5])_x86_64|manylinux2014_x86_64)(\.[\w.]+)?\.whl$")


def check_built_wheel(name: str, filename: str, data: bytes) -> None:
    """Refuse a wheel built here unless it is the named project and installs on the bases."""
    if normalized(filename.split("-", 1)[0]) != name:
        raise PackagingError(f"{name}'s source built {filename}, a different project")
    if not _WHEEL_TAG.search(filename):
        raise PackagingError(f"{name} built {filename}, which does not install on the bases "
                             "(CPython 3.12, Linux x86_64, manylinux_2_35 or older)")
    pure = filename.endswith("-none-any.whl")
    with zipfile.ZipFile(io.BytesIO(data)) as wheel:
        compiled = [entry for entry in wheel.namelist() if PurePosixPath(entry).suffix in _COMPILED]
    if pure and compiled:
        raise PackagingError(f"{name}'s wheel {filename} says it is pure Python but holds {compiled[0]}")


def _built_wheel(wheels: dict[str, bytes], name: str) -> str:
    built = [filename for filename in wheels if normalized(filename.split("-", 1)[0]) == name]
    if len(built) != 1:
        raise PackagingError(f"expected one wheel of {name}, got {built}")
    return built[0]


def _pinned(wheels: dict[str, bytes], filename: str) -> str:
    name, version = filename.split("-")[:2]
    return f"{normalized(name)}=={version} --hash=sha256:{hashlib.sha256(wheels[filename]).hexdigest()}"


def install_list(project: Project, wheels: dict[str, bytes], project_wheel_name: str,
                 built: frozenset[str] = frozenset()) -> str:
    """``requirements.txt``: what the job installs, one ``name==version`` per line with its hashes.
    The lock's pins keep their hashes, except those built here from source (``built``); what was
    built here (those, the interface from its archive, each git dependency, and the project itself)
    is pinned to its wheel (in ``wheels``, by file name)."""
    lines = [requirement.line for requirement in project.lock
             if requirement.pin.startswith("==") and requirement.name not in built]
    lines += [_pinned(wheels, _built_wheel(wheels, requirement.name)) for requirement in project.lock
              if requirement.pin.startswith("@") or requirement.name in built]
    lines.append(_pinned(wheels, project_wheel_name))
    return "".join(f"{line}\n" for line in sorted(lines))


def built_sources(sources: dict[str, dict[str, str]], wheels: dict[str, bytes]) -> list[dict]:
    """``built.json``: each dependency built here from source, where its source came from, its
    wheel, the wheel's sha256, and whether it holds compiled code."""
    records = []
    for name in sorted(sources):
        filename = _built_wheel(wheels, name)
        records.append({"name": name, **sources[name], "wheel": filename,
                        "sha256": hashlib.sha256(wheels[filename]).hexdigest(),
                        "compiled": not filename.endswith("-none-any.whl")})
    return records


def package_project(root: Path, out: Path, *,
                    download: Callable[[tuple[Requirement, ...], Path], dict | None] = download_locked,
                    ) -> Path:
    """Check the project folder ``root`` and write its submission zip to ``out``."""
    project = read_project(root)
    out = Path(out)
    with tempfile.TemporaryDirectory(prefix="real2sim-package-") as work:
        folder = Path(work)
        sources = download(project.lock, folder) or {}
        wheels = {path.name: path.read_bytes() for path in sorted(folder.glob("*.whl"))}
    name, wheel = project_wheel(project)
    wheels[name] = wheel
    files = {f"{WHEELS}{filename}": data for filename, data in wheels.items()}
    files[REQUIREMENTS] = install_list(project, wheels, name, frozenset(sources)).encode()
    if sources:
        files[BUILT] = (json.dumps(built_sources(sources, wheels), indent=2) + "\n").encode()
    files[PYPROJECT] = (project.root / PYPROJECT).read_bytes()
    out.write_bytes(_zip_bytes(files))
    return out


def _entry_problem(info: zipfile.ZipInfo) -> str | None:
    name = info.filename
    path = PurePosixPath(name)
    if name.startswith("/") or "\\" in name or ":" in name or ".." in path.parts:
        return "is not a plain relative path"
    if stat.S_ISLNK(info.external_attr >> 16):
        return "is a link"
    if info.is_dir():
        return None if name == WHEELS else "is a folder other than wheels/"
    if name in (PYPROJECT, REQUIREMENTS, BUILT):
        return None
    if name.startswith(WHEELS) and len(path.parts) == 2 and name.endswith(".whl"):
        return None
    return f"is not {PYPROJECT}, {REQUIREMENTS}, {BUILT} or a wheel directly inside wheels/"


def read_submission(path: Path) -> Submission:
    """Check a submission zip and read its declaration. Raises :class:`SubmissionError`."""
    path = Path(path)
    try:
        archive = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as exc:
        raise SubmissionError(f"{path.name} is not a readable zip: {exc}") from exc
    with archive:
        entries = archive.infolist()
        if len(entries) > MAX_ENTRIES:
            raise SubmissionError(f"{path.name} has {len(entries)} entries; the limit is {MAX_ENTRIES}")
        names = [info.filename for info in entries]
        if len(set(names)) != len(names):
            raise SubmissionError(f"{path.name} names the same entry twice")
        for info in entries:
            problem = _entry_problem(info)
            if problem:
                raise SubmissionError(f"{info.filename!r} {problem}")
        if sum(info.file_size for info in entries) > MAX_UNPACKED_BYTES:
            raise SubmissionError(f"{path.name} unpacks to more than {MAX_UNPACKED_BYTES >> 30} GiB")
        for name in (PYPROJECT, REQUIREMENTS):
            if name not in names:
                raise SubmissionError(f"{path.name} has no {name} at its top level")
            if archive.getinfo(name).file_size > MAX_TEXT_BYTES:
                raise SubmissionError(f"{name} is larger than {MAX_TEXT_BYTES} bytes")
        try:
            document = tomllib.loads(archive.read(PYPROJECT).decode("utf-8"))
            pinned = archive.read(REQUIREMENTS).decode("utf-8")
            git = json.loads(archive.read(BUILT)) if BUILT in names else []
        except (UnicodeDecodeError, ValueError) as exc:
            raise SubmissionError(f"{PYPROJECT}, {REQUIREMENTS} or {BUILT} is unreadable: {exc}") from exc
        if not isinstance(git, list):
            raise SubmissionError(f"{BUILT} is not a list")
    wheels = [PurePosixPath(name).name for name in names
              if name.startswith(WHEELS) and name.endswith(".whl")]

    project = (document.get("project") or {}).get("name")
    if not isinstance(project, str) or not _PROJECT_NAME.fullmatch(project):
        raise SubmissionError(f"{PYPROJECT} needs a [project] name made of letters, digits, '.', '-' and '_'")
    table = (document.get("tool") or {}).get("real2sim")
    if not isinstance(table, dict):
        raise SubmissionError(f"{PYPROJECT} has no [tool.real2sim] table")
    try:
        requirements = PipelineRequirements.from_table(table)
    except ValueError as exc:
        raise SubmissionError(str(exc)) from exc
    if not any(normalized(wheel.split("-", 1)[0]) == normalized(project) for wheel in wheels):
        raise SubmissionError(f"wheels/ has no wheel of {project} itself")
    installed = set()
    for number, line in enumerate(pinned.splitlines(), 1):
        match = _PINNED.fullmatch(line)
        if not match:
            raise SubmissionError(f"{REQUIREMENTS} line {number} is not name==version with sha256 hashes")
        installed.add(normalized(match[1]))
    if normalized(project) not in installed:
        raise SubmissionError(f"{REQUIREMENTS} does not install {project} itself")
    for source in git:
        known = isinstance(source, dict) and (
            re.fullmatch(r"[0-9a-f]{40}", str(source.get("commit")))
            or re.fullmatch(r"[0-9a-f]{64}", str(source.get("archive_sha256"))))
        if not (known and source.get("wheel") in wheels):
            raise SubmissionError(f"{BUILT} lists {source!r}, not a source and a wheel of the zip")

    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return Submission(path=path, sha256=digest.hexdigest(), project=project,
                      requirements=requirements, declared=table)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m submissions.package", description=__doc__.split("\n")[0])
    parser.add_argument("--project", type=Path, required=True, help="the project's source folder")
    parser.add_argument("--out", type=Path, required=True, help="where to write the zip")
    args = parser.parse_args(argv)
    try:
        out = package_project(args.project, args.out)
        checked = read_submission(out)
    except (PackagingError, SubmissionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"submission": str(out), "sha256": checked.sha256}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
