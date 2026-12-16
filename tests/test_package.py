"""Package a project folder into a submission zip, check a zip, and the check's container script."""
import hashlib
import io
import json
import shutil
import stat
import subprocess
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from submissions.bases import BASES, INSTALL, _apt
from submissions.check import check_script
from submissions.package import (
    LOCK,
    PackagingError,
    SubmissionError,
    check_buildable,
    check_built_wheel,
    package_project,
    read_lock,
    read_submission,
)

HASH = "--hash=sha256:" + "a" * 64
PYPROJECT = (
    '[project]\nname = "my-pipeline"\nversion = "1.0"\ndependencies = ["numpy==2.4.6"]\n\n'
    '[tool.real2sim]\npipeline = "my_pipeline.pipeline:Pipeline"\nbase = "cpu-python3.12"\n'
    "timeout_seconds = 600\n")


def stub_download(lock, wheels, *, from_source=()):
    """Stands in for pip and the builder: one wheel per locked name, so packaging runs without the
    internet or Docker. Names in ``from_source`` get a compiled wheel, as if built from source."""
    sources = {}
    for requirement in lock:
        name = requirement.name.replace("-", "_")
        if requirement.name in from_source:
            (wheels / f"{name}-1-cp312-cp312-manylinux_2_28_x86_64.whl").write_bytes(b"compiled")
            sources[requirement.name] = {"archive": f"{name}-1.tar.gz", "archive_sha256": "c" * 64}
            continue
        (wheels / f"{name}-1-py3-none-any.whl").write_bytes(b"w")
        if requirement.git:
            sources[requirement.name] = {"git": requirement.git[0], "commit": requirement.git[1]}
    return sources


def project(root: Path) -> Path:
    """A project folder: a pipeline package under src/, its pyproject and its lock."""
    (root / "src/my_pipeline").mkdir(parents=True)
    (root / "src/my_pipeline/__init__.py").write_text("")
    (root / "src/my_pipeline/pipeline.py").write_text("class Pipeline: ...\n")
    (root / "src/my_pipeline/prompt.txt").write_text("build a scene")
    (root / "pyproject.toml").write_text(PYPROJECT)
    (root / LOCK).write_text(f"numpy==2.4.6 \\\n    {HASH}\n")
    return root


def submission_zip(path: Path, requirements: str, *, extra: zipfile.ZipInfo | None = None) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("pyproject.toml", PYPROJECT)
        archive.writestr("requirements.txt", requirements)
        archive.writestr("wheels/my_pipeline-1.0-py3-none-any.whl", b"w")
        if extra is not None:
            archive.writestr(extra, b"x")
    return path


class PackageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))

    def test_a_project_folder_becomes_a_zip_that_installs_exactly_its_lock_by_hash(self):
        out = package_project(project(self.tmp / "project"), self.tmp / "s.zip", download=stub_download)

        checked = read_submission(out)
        self.assertEqual(checked.project, "my-pipeline")
        with zipfile.ZipFile(out) as archive:
            self.assertEqual(sorted(archive.namelist()), [
                "pyproject.toml", "requirements.txt", "wheels/my_pipeline-1.0-py3-none-any.whl",
                "wheels/numpy-1-py3-none-any.whl"])
            own = archive.read("wheels/my_pipeline-1.0-py3-none-any.whl")
            # The lock's pins, and the project's own wheel by its hash.
            self.assertEqual(archive.read("requirements.txt").decode().splitlines(), [
                f"my-pipeline==1.0 --hash=sha256:{hashlib.sha256(own).hexdigest()}", f"numpy==2.4.6 {HASH}"])
            wheel = zipfile.ZipFile(archive.open("wheels/my_pipeline-1.0-py3-none-any.whl"))
        # The project's own source, data files included, at its import paths; no build tool ran.
        self.assertLessEqual({"my_pipeline/__init__.py", "my_pipeline/pipeline.py", "my_pipeline/prompt.txt"},
                             set(wheel.namelist()))

    def test_packaging_twice_gives_the_same_zip(self):
        root = project(self.tmp / "project")
        first = package_project(root, self.tmp / "a.zip", download=stub_download)
        second = package_project(root, self.tmp / "b.zip", download=stub_download)
        self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_a_project_we_cannot_read_or_pin_is_refused(self):
        cases = [
            (lambda root: (root / LOCK).write_text("numpy>=2\n"), "is not pinned with =="),
            (lambda root: (root / LOCK).write_text("numpy==2.4.6\n"), "numpy has no --hash"),
            (lambda root: (root / LOCK).write_text(f"--extra-index-url https://evil.example {HASH}\n"),
             "options such as --extra-index-url are not allowed"),
            (lambda root: (root / LOCK).write_text(f"numpy @ https://evil.example/n.tar.gz {HASH}\n"),
             "the only URLs allowed are git repositories at a commit"),
            (lambda root: (root / "setup.py").write_text(""), "setup.py is not allowed"),
            (lambda root: (root / "src/my_pipeline/fast.so").write_bytes(b"\x7fELF"), "fast.so is compiled code"),
            (lambda root: shutil.rmtree(root / "src"), "no source for 'my_pipeline'"),
        ]
        for number, (change, problem) in enumerate(cases):
            with self.subTest(problem):
                root = project(self.tmp / f"project{number}")
                change(root)
                with self.assertRaisesRegex(PackagingError, problem):
                    package_project(root, self.tmp / "s.zip", download=stub_download)

    def test_the_lock_reads_uv_output_with_the_interface_archive(self):
        url = "https://github.com/momentum-research-labs/real2sim-submission-example/archive/" + "0" * 40 + ".tar.gz"
        lock = read_lock(f"# a comment\nnumpy==2.4.6 \\\n    {HASH} \\\n    {HASH}\n    # via x\n"
                         f"real2sim-submission-example @ {url} \\\n    {HASH}\n")
        self.assertEqual([(r.name, r.pin, len(r.hashes)) for r in lock],
                         [("numpy", "==2.4.6", 2), ("real2sim-submission-example", f"@ {url}", 1)])

    def test_a_git_dependency_pinned_to_a_commit_ships_as_its_built_wheel_and_is_recorded(self):
        commit = "95afccc22658c461ab1042a048ae4e9c24bc2a47"
        root = project(self.tmp / "project")
        (root / LOCK).write_text(f"numpy==2.4.6 {HASH}\n"
                                 f"pyroki @ git+https://github.com/chungmin99/pyroki.git@{commit}\n")

        out = package_project(root, self.tmp / "s.zip", download=stub_download)

        read_submission(out)
        with zipfile.ZipFile(out) as archive:
            built = archive.read("wheels/pyroki-1-py3-none-any.whl")
            digest = hashlib.sha256(built).hexdigest()
            self.assertIn(f"pyroki==1 --hash=sha256:{digest}", archive.read("requirements.txt").decode())
            self.assertEqual(json.loads(archive.read("built.json")), [{
                "name": "pyroki", "git": "https://github.com/chungmin99/pyroki.git", "commit": commit,
                "wheel": "pyroki-1-py3-none-any.whl", "sha256": digest, "compiled": False}])

    def test_a_dependency_with_only_source_ships_as_the_wheel_built_from_it_and_is_recorded(self):
        root = project(self.tmp / "project")
        out = package_project(root, self.tmp / "s.zip",
                              download=lambda lock, wheels: stub_download(lock, wheels, from_source={"numpy"}))

        read_submission(out)
        with zipfile.ZipFile(out) as archive:
            name = "numpy-1-cp312-cp312-manylinux_2_28_x86_64.whl"
            digest = hashlib.sha256(archive.read(f"wheels/{name}")).hexdigest()
            pinned = archive.read("requirements.txt").decode()
            # Installed by the built wheel's hash, not the hashes the lock lists for the index's files.
            self.assertIn(f"numpy==1 --hash=sha256:{digest}", pinned)
            self.assertNotIn(HASH, pinned)
            self.assertEqual(json.loads(archive.read("built.json")), [{
                "name": "numpy", "archive": "numpy-1.tar.gz", "archive_sha256": "c" * 64,
                "wheel": name, "sha256": digest, "compiled": True}])

    def test_a_source_that_builds_with_cuda_is_refused(self):
        for files in ({"setup.py": "from torch.utils.cpp_extension import CUDAExtension"},
                      {"setup.py": "", "kernels/add.cu": "__global__ void add() {}"}):
            with self.subTest(sorted(files)), TemporaryDirectory() as tmp:
                for name, text in files.items():
                    (Path(tmp) / name).parent.mkdir(parents=True, exist_ok=True)
                    (Path(tmp) / name).write_text(text)
                with self.assertRaisesRegex(PackagingError, "CUDA's toolchain"):
                    check_buildable("fast", Path(tmp))

    def test_a_source_lists_its_build_backend(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "pyproject.toml").write_text('[build-system]\nrequires = ["hatchling>=1.27"]\n')
            self.assertEqual(check_buildable("thing", Path(tmp)), ["hatchling>=1.27", "wheel"])

    def test_a_git_dependency_must_be_a_public_repository_at_a_full_commit(self):
        refused = [
            "pyroki @ git+https://github.com/chungmin99/pyroki.git@main",
            "pyroki @ git+https://github.com/chungmin99/pyroki.git@95afccc",
            "pyroki @ git+https://github.com/chungmin99/pyroki.git",
            "pyroki @ git+https://token@github.com/chungmin99/pyroki.git@" + "a" * 40,
            "pyroki @ git+ssh://git@github.com/chungmin99/pyroki.git@" + "a" * 40,
        ]
        for line in refused:
            with self.subTest(line), self.assertRaisesRegex(PackagingError, "full\\s+40-character commit"):
                read_lock(line + "\n")

    def test_a_wheel_built_here_must_install_on_the_bases(self):
        def wheel(*names):
            out = io.BytesIO()
            with zipfile.ZipFile(out, "w") as archive:
                for name in names:
                    archive.writestr(name, b"")
            return out.getvalue()

        check_built_wheel("pyroki", "pyroki-0.0.0-py3-none-any.whl", wheel("pyroki/__init__.py"))
        check_built_wheel("lzfse", "lzfse-0.4.1-cp312-cp312-manylinux_2_28_x86_64.whl", wheel("lzfse.so"))
        cases = [
            ("pyroki-0.0.0-cp312-cp312-linux_x86_64.whl", wheel("pyroki/_fast.so"), "does not install on the bases"),
            ("pyroki-0.0.0-cp312-cp312-manylinux_2_39_x86_64.whl", wheel("pyroki/_fast.so"),
             "does not install on the bases"),
            ("pyroki-0.0.0-py3-none-any.whl", wheel("pyroki/_fast.so"), "says it is pure Python"),
            ("other-0.0.0-py3-none-any.whl", wheel("other/__init__.py"), "a different project"),
        ]
        for filename, data, problem in cases:
            with self.subTest(problem), self.assertRaisesRegex(PackagingError, problem):
                check_built_wheel("pyroki", filename, data)

    def test_a_zip_the_job_would_not_install_is_refused(self):
        pinned = f"my-pipeline==1.0 {HASH}\n"
        link = zipfile.ZipInfo("wheels/link.whl")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        cases = [
            # requirements.txt goes to pip as it is, so it may only pin wheels by hash.
            (f"--extra-index-url https://evil.example\n{pinned}", None, "line 1 is not name==version"),
            ("my-pipeline==1.0\n", None, "line 1 is not name==version"),
            (pinned.replace("my-pipeline", "numpy"), None, "does not install my-pipeline"),
            (pinned, zipfile.ZipInfo("../escape.whl"), "plain relative path"),
            (pinned, link, "is a link"),
            (pinned, zipfile.ZipInfo("setup.py"), "or a wheel directly inside wheels/"),
        ]
        for requirements, extra, problem in cases:
            with self.subTest(problem), self.assertRaisesRegex(SubmissionError, problem):
                read_submission(submission_zip(self.tmp / "s.zip", requirements, extra=extra))


class CheckTest(unittest.TestCase):
    def test_the_check_readies_the_base_installs_like_the_job_then_imports_the_pipeline(self):
        with TemporaryDirectory() as tmp:
            submission = read_submission(submission_zip(Path(tmp) / "s.zip", f"my-pipeline==1.0 {HASH}\n"))
        script = check_script(submission)

        setup = script.index(BASES[submission.requirements.base].setup)
        install = script.index(INSTALL)
        imports = script.index("importlib.import_module('my_pipeline.pipeline'), 'Pipeline'")
        self.assertLess(setup, install)
        self.assertLess(install, imports)


if __name__ == "__main__":
    unittest.main()


class AptSetupTest(unittest.TestCase):
    """A base's setup against a stand-in ``apt-get`` that fails its first updates or installs."""

    def run_setup(self, failing_updates: int, *, failing_installs: int = 0):
        with TemporaryDirectory() as tmp:
            bin_dir, calls = Path(tmp) / "bin", Path(tmp) / "calls"
            bin_dir.mkdir()
            fake = bin_dir / "apt-get"
            fake.write_text(
                "#!/bin/bash\n"
                f"echo \"$*\" >> {calls}\n"
                f"if [[ \" $* \" == *\" update \"* ]]; then\n"
                f"  [ $(grep -c ' update' {calls}) -le {failing_updates} ] && exit 100\n"
                "  exit 0\n"
                "fi\n"
                f"[ $(grep -c ' install' {calls}) -le {failing_installs} ] && exit 100\n"
                "exit 0\n")
            fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
            # No set -e, as with a runner that forgets it: the setup must still stop the script.
            script = f"{_apt('python3', attempts=3, wait_seconds=0)}\necho after-setup\n"
            done = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                                  env={"PATH": f"{bin_dir}:/usr/bin:/bin"}, check=False)
            return done, calls.read_text().splitlines()

    def test_a_failed_update_is_retried_then_the_packages_install(self):
        done, calls = self.run_setup(failing_updates=2)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(sum(" update" in call for call in calls), 3)
        self.assertTrue(calls[-1].endswith("python3"))
        self.assertIn("retrying", done.stderr)
        self.assertIn("after-setup", done.stdout)

    def test_updates_that_keep_failing_stop_the_script_and_say_why(self):
        done, calls = self.run_setup(failing_updates=99)
        self.assertEqual(done.returncode, 1)
        self.assertIn("apt-get update failed 3 times", done.stderr)
        self.assertFalse(any("install" in call for call in calls))
        self.assertNotIn("after-setup", done.stdout)

    def test_a_failed_install_is_retried_after_a_fresh_update(self):
        done, calls = self.run_setup(failing_updates=0, failing_installs=1)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual([call.split()[2] for call in calls], ["update", "install", "update", "install"])
        self.assertIn("apt-get install failed (attempt 1 of 3)", done.stderr)
        self.assertIn("after-setup", done.stdout)

    def test_installs_that_keep_failing_stop_the_script_and_say_why(self):
        done, calls = self.run_setup(failing_updates=0, failing_installs=99)
        self.assertEqual(done.returncode, 1)
        self.assertIn("apt-get install failed 3 times", done.stderr)
        self.assertEqual(sum(" install" in call for call in calls), 3)
        self.assertNotIn("after-setup", done.stdout)
