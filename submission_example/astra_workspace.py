"""Transport for the Raw Astra submission. Workspace operations run inside the original GPU image."""
import base64
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import uuid


UPSTREAM_REVISION = "73739abe212f963e8a9f5862b27bca370df091a7"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Workspace:
    def __init__(self, container, source_digest, output):
        self.container = container
        self.source_digest, self.output = source_digest, output
        self.sequence = 0
        self.original = self.run("prepare", {"sha256": source_digest, "revision": UPSTREAM_REVISION})
        self.episode = self.original["episode"]

    def run(self, operation, value):
        command = ["docker", "exec", "-i", self.container, "python", "/tmp/submission_worker.py", operation]
        raw = subprocess.check_output(command, input=json.dumps(value).encode())
        return json.loads(raw)

    def call(self, arguments):
        self.sequence += 1
        answer = self.run("tool", {"arguments": arguments, "sequence": self.sequence})
        return answer["result"], base64.b64decode(answer["image"], validate=True) if answer["image"] is not None else None

    def finish(self, construction) -> Path:
        receipt = self.run("finish", dict(self.original, construction=construction, sha256=self.source_digest,
                                          run_id=f"{self.episode['task_id']}-raw-astra-{uuid.uuid4().hex}"))
        archive = self.output / "candidate.tar.gz"
        subprocess.run(["docker", "cp", self.container + ":/tmp/submission-candidate.tar.gz", str(archive)], check=True)
        if sha256(archive) != receipt["sha256"]:
            raise ValueError("candidate changed in transfer")
        return archive


@contextmanager
def raw_workspace(episode, robot_urdf, output_dir):
    """Offer prepared Panda10 input to the pinned GPU worker. Provider credentials stay on the host."""
    if not episode.is_file():
        raise ValueError("Raw Astra expects a Panda10 prepared episode .tar.gz")
    image = os.environ.get("REAL2SIM_ASTRA_IMAGE")
    if not image:
        raise ValueError("Set REAL2SIM_ASTRA_IMAGE to the benchmark's compatible constructor image")
    source_digest = sha256(episode)
    name = "real2sim-astra-" + uuid.uuid4().hex
    args = ["docker", "create", "--name", name, "--gpus", "all", "--network", "none",
            "--mount", f"type=bind,src={episode.resolve()},dst=/input/episode.tar.gz,readonly",
            "--mount", f"type=bind,src={Path(__file__).resolve()},dst=/tmp/submission_worker.py,readonly",
            "--env", "PYTHONPATH=/out/upstream:/opt/real2sim/runners"]
    if robot_urdf is not None:
        args.extend(["--mount", f"type=bind,src={robot_urdf.resolve()},dst=/input/robot.urdf,readonly"])
    # The container can only write its disposable filesystem. The contributor's source and key stay outside.
    subprocess.run([*args, "--entrypoint", "sleep", image, "172800"], check=True, stdout=subprocess.DEVNULL)
    try:
        subprocess.run(["docker", "start", name], check=True, stdout=subprocess.DEVNULL)
        yield Workspace(name, source_digest, output_dir)
    finally:
        subprocess.run(["docker", "rm", "--force", name], check=True, stdout=subprocess.DEVNULL)


ROOT = Path("/out")
CHECKOUT = ROOT / "upstream"
LIVE = CHECKOUT / "examples/live"
RUNTIME = Path("/opt/robosimstudio")
PACKET = Path("/input/episode.tar.gz")
ROBOT_URDF = Path("/input/robot.urdf")
ARCHIVE = Path("/tmp/submission-candidate.tar.gz")


def prepare(args):
    from panda_episode_sources import extract_prepared
    from rss_upstream_worker import (REVISION, file_sha256, prepare_condition, restore_prepared_references, source_hashes)
    prepared = ROOT / "prepared"
    info = extract_prepared(PACKET, args["sha256"], prepared)
    shutil.move(prepared / "source", ROOT / "source")
    shutil.copyfile(ROOT / "source/dataset-commands.json", ROOT / "dataset-commands.json")
    if ROBOT_URDF.is_file():
        target = ROOT / "source/robot.urdf"
        if target.exists():
            raise ValueError("the episode already supplies source/robot.urdf")
        shutil.copyfile(ROBOT_URDF, target)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=RUNTIME, text=True).strip()
    if revision != REVISION or revision != args["revision"]:
        raise ValueError("unexpected RoboSimStudio revision")
    subprocess.run(["git", "clone", "--shared", "--no-hardlinks", str(RUNTIME), str(CHECKOUT)], check=True)
    (CHECKOUT / ".venv").symlink_to(RUNTIME / ".venv", target_is_directory=True)
    original = source_hashes(CHECKOUT)
    if original != source_hashes(RUNTIME):
        raise ValueError("the starter differs from the pinned runtime")
    prepare_condition(CHECKOUT, RUNTIME, "minimal")
    baseline = source_hashes(CHECKOUT, original)
    restore_prepared_references(prepared / "live", LIVE)
    references = {str(p.relative_to(ROOT)): file_sha256(p)
                  for directory in (LIVE / "ref", ROOT / "source")
                  for p in directory.rglob("*") if p.is_file()}
    references["dataset-commands.json"] = file_sha256(ROOT / "dataset-commands.json")
    for name in ("commands.json", "annotations.json"):
        references[str((LIVE / name).relative_to(ROOT))] = file_sha256(LIVE / name)
    return {"episode": info["episode"], "starter": baseline, "references": references}


def tool(args):
    from rss_upstream_worker import UpstreamTools
    try:
        result = UpstreamTools(CHECKOUT, ROOT).execute(args["arguments"], sequence=args["sequence"])
    except Exception as error:
        result = {"error": type(error).__name__, "message": str(error)}
    encoded = None
    if "image_path" in result:
        path = (ROOT / result["image_path"]).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError("image is outside the workspace")
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"result": result, "image": encoded}


def finish(args):
    from rss_candidate import EPISODE, NATIVE_EXECUTABLES, SCENE, SCHEMA, selected_file
    from rss_upstream_worker import changed_source_files, file_sha256, source_hashes

    if changed_source_files(args["starter"], source_hashes(CHECKOUT, args["starter"])):
        raise ValueError("the construction changed the original simulator toolkit")
    files = {}
    for directory in (CHECKOUT, ROOT / "source"):
        for path in directory.rglob("*"):
            name = path.relative_to(ROOT).as_posix()
            if selected_file(name) and path.is_file():
                if not path.resolve().is_relative_to(ROOT):
                    raise ValueError("external asset in candidate: " + name)
                files[name] = {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
    commands = ROOT / "dataset-commands.json"
    files[commands.name] = {"bytes": commands.stat().st_size, "sha256": file_sha256(commands)}
    if any(files.get(name, {}).get("sha256") != expected for name, expected in args["references"].items()):
        raise ValueError("the construction changed its recorded inputs")
    execution = dict(phase="finished", run_id=args["run_id"], input_sha256=args["sha256"],
                     final_scene_sha256=files[SCENE]["sha256"], upstream_fidelity=True)
    candidate = dict(schema=SCHEMA, source_ref=".", run_id=execution["run_id"], input_sha256=args["sha256"],
                     final_scene_sha256=files[SCENE]["sha256"], upstream_fidelity=True, execution=execution,
                     construction=args["construction"], reference_hashes=args["references"], files=files,
                     executable_paths=sorted(NATIVE_EXECUTABLES & files.keys()))
    with tarfile.open(ARCHIVE, "w:gz", compresslevel=1) as output:
        metadata = json.dumps(candidate, sort_keys=True).encode()
        member = tarfile.TarInfo("candidate.json")
        member.size = len(metadata)
        output.addfile(member, io.BytesIO(metadata))
        for name in [EPISODE, *sorted(files.keys() - {EPISODE})]:
            member = tarfile.TarInfo(name)
            member.size = files[name]["bytes"]
            member.mode = 0o755 if name in NATIVE_EXECUTABLES else 0o644
            with (ROOT / name).open("rb") as stream:
                output.addfile(member, stream)
    # Re-read the bytes that actually went into the tar, including files a live process could have changed.
    with tarfile.open(ARCHIVE, "r|gz") as packed:
        for member in packed:
            if member.name in files:
                with packed.extractfile(member) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != files[member.name]["sha256"]:
                        raise ValueError("candidate changed while packing: " + member.name)
    return {"sha256": file_sha256(ARCHIVE)}


if __name__ == "__main__":
    sys.path.insert(0, "/opt/real2sim/runners")
    if sys.argv[1] == "finish":
        subprocess.run(["./ctl", "quit"], cwd=LIVE, capture_output=True, timeout=30)
    action = {"prepare": prepare, "tool": tool, "finish": finish}[sys.argv[1]]
    print(json.dumps(action(json.load(sys.stdin))), flush=True)
