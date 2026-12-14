"""Install a submission zip into its base and import its pipeline, the way a job does.

    python -m submissions.check submission.zip

Needs Docker that runs ``linux/amd64`` images (on an Apple-silicon Mac, one with Rosetta or QEMU).
It checks the zip (:func:`submissions.package.read_submission`), starts the base's public image,
runs the base's setup, installs the zip with the job's own commands (:data:`submissions.bases.INSTALL`:
offline, by hash, then ``pip check``), and imports the class ``[tool.real2sim] pipeline`` names. It
does not run a build: that needs an episode, a GPU for the GPU bases, and whatever secrets the
pipeline reads. Passing means the zip installs and your pipeline imports on the base, as in a job.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .bases import BASES, INSTALL
from .package import Submission, SubmissionError, read_submission

#: Unpacks the zip, read from standard input, at /submission.
_UNPACK = ('python3 -c "import io, sys, zipfile; '
           "zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read())).extractall('/submission')\"\n")


def check_script(submission: Submission) -> str:
    """The shell the check runs in the base's container: the base's setup, the zip unpacked, the
    job's install, then the pipeline's import from outside the zip's folder, in isolated mode."""
    module, name = submission.requirements.pipeline.split(":")
    base = BASES[submission.requirements.base]
    imports = (f"cd /tmp && /venv/bin/python -I -c "
               f"\"import importlib; print(getattr(importlib.import_module('{module}'), '{name}'))\"\n")
    return f"set -euo pipefail\n{base.setup}\n{_UNPACK}{INSTALL}{imports}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m submissions.check", description=__doc__.split("\n")[0])
    parser.add_argument("submission", type=Path, help="the submission zip")
    args = parser.parse_args(argv)
    try:
        submission = read_submission(args.submission)
    except SubmissionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    image = BASES[submission.requirements.base].image
    print(f"{submission.requirements.base.value}: {image}", file=sys.stderr)
    with submission.path.open("rb") as zip_file:
        done = subprocess.run(["docker", "run", "--rm", "-i", "--platform", "linux/amd64", image,
                               "bash", "-c", check_script(submission)], stdin=zip_file, check=False)
    print("installed and imported" if done.returncode == 0 else f"failed (exit {done.returncode})",
          file=sys.stderr)
    return done.returncode


if __name__ == "__main__":
    raise SystemExit(main())
