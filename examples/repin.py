"""Pin both examples to one interface commit: the archive URL in each pyproject.toml and
requirements.lock, and the archive's sha256 in the lock.

    python examples/repin.py <40-character commit> <sha256 of that commit's archive>

The examples import submissions.harness from the pinned interface, so pin a commit that has it.
A commit cannot pin itself, so the pin is always an earlier commit than the one the examples are in.
"""
import re
import sys
from pathlib import Path

ARCHIVE = re.compile(r"(real2sim-submission-example(?:\[mujoco\])? @ https://github\.com/momentum-research-labs/"
                     r"real2sim-submission-example/archive/)[^.]+(\.tar\.gz)")
HASH = re.compile(r"(real2sim-submission-example @ \S+ \\\n    --hash=sha256:)[0-9a-f]{64}")


def repin(folder: Path, commit: str, sha256: str) -> None:
    for name in ("pyproject.toml", "requirements.lock"):
        path = folder / name
        text, count = ARCHIVE.subn(rf"\g<1>{commit}\g<2>", path.read_text())
        if count != 1:
            raise SystemExit(f"{path}: expected one interface archive, found {count}")
        if name == "requirements.lock":
            text, count = HASH.subn(rf"\g<1>{sha256}", text)
            if count != 1:
                raise SystemExit(f"{path}: expected one interface hash, found {count}")
        path.write_text(text)


if __name__ == "__main__":
    commit, sha256 = sys.argv[1:3]
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise SystemExit(__doc__)
    for folder in sorted(Path(__file__).parent.iterdir()):
        if (folder / "requirements.lock").is_file():
            repin(folder, commit, sha256)
