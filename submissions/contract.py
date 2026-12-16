"""The structural check every built scene must pass, whatever its format: the README's "Every
scene opens as a Simulation".

    checked = check_output(output, output_dir, joint_names=episode.joint_names, pipeline=pipeline)

A scene must:

- open as a ``Simulation`` (``open_output``), and for MJCF, name only files inside the output folder;
- drive joints that start with the recorded joints, in episode order, each named once; the robot's
  other joints may follow. Never ``gripper_close``, which is the ``Action``'s own field;
- observe at least one image, each from a named camera and ``(height, width, 3)`` uint8, one finite
  position per joint, and a finite gripper closure;
- hold the observed positions for :data:`STEPS` steps of :data:`STEP_S` seconds with every
  observation as above, and advance ``time_s``;
- give a ``scoring_state()`` that is JSON without NaN or infinity.

It has two halves, because opening a scene can run the pipeline's code. :func:`probe` opens the
scene and reports facts, never raising; :func:`judge` applies the rules above to that report and
raises :class:`ContractError` with what to change. :func:`check_output` does both in one process,
as a harness checks its own scene while it builds. :func:`probe_live` reports on a RoboSimStudio
scene its live page has already built. How well a scene matches the recording is not checked here.
"""
from __future__ import annotations

import importlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath

import numpy as np

from . import Action, PipelineOutput, SceneFormat, open_output

#: The ``Action`` field for the gripper, which no joint may be named.
GRIPPER_ACTUATOR = "gripper_close"


class ContractError(ValueError):
    """The output does not meet the contract. The message says what to change."""

#: Steps a scene holds still for. Enough to catch an unstable scene, cheap enough to run every attempt.
STEPS = 200
#: Seconds per step: 50 Hz, 4 s in all.
STEP_S = 0.02

#: MJCF attributes that name a file or a folder: ``file`` on include, mesh, texture, hfield and skin;
#: a cube texture's six faces; and the compiler's asset folders.
_PATH_ATTRIBUTES = frozenset({"file", "fileback", "filedown", "filefront", "fileleft", "fileright",
                              "fileup", "assetdir", "meshdir", "texturedir"})


def check_files(scene: Path, output_dir: Path) -> None:
    """Raise ``ValueError`` for an MJCF scene, or a file it includes, that names a path outside
    ``output_dir``.

    Every path must be relative and free of ``..``, so joined to the scene's folder or an asset
    folder it stays inside. Its target, if it exists, must also resolve inside, so a link out is
    refused too. Reads XML only; opens nothing with MuJoCo.
    """
    root = Path(output_dir).resolve()
    pending, seen = [Path(scene)], set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        try:
            elements = ET.parse(current).iter()
        except (ET.ParseError, OSError) as exc:
            raise ValueError(f"{current.name} is not readable XML: {exc}") from exc
        for element in elements:
            for attribute, value in element.attrib.items():
                if attribute not in _PATH_ATTRIBUTES:
                    continue
                path = PurePosixPath(value.replace("\\", "/"))
                target = (Path(scene).parent / path).resolve()
                if (path.is_absolute() or ".." in path.parts or ":" in value
                        or (target.exists() and not target.is_relative_to(root))):
                    raise ValueError(
                        f"<{element.tag} {attribute}={value!r}> names a file outside the output "
                        f"folder; every file must be a path inside it, relative to {Path(scene).name}, "
                        "without '..'")
                if element.tag == "include" and attribute == "file" and target.is_file():
                    pending.append(target)


def _facts(observation) -> dict:
    """What one observation looks like, as JSON."""
    images = dict(getattr(observation, "images", None) or {})
    cameras = {}
    for name, image in images.items():
        image = np.asarray(image)
        cameras[str(name)] = {"shape": list(image.shape), "dtype": str(image.dtype)}
    joints = np.asarray(getattr(observation, "joint_position", ()), dtype=float).ravel()
    gripper = getattr(observation, "gripper_close", None)
    return {"type": type(observation).__name__, "cameras": cameras, "joints": int(joints.size),
            "finite": bool(np.isfinite(joints).all() and gripper is not None
                           and np.isfinite(float(gripper)))}


def probe(output: PipelineOutput, output_dir: Path, pipeline: object | None = None) -> dict:
    """Open ``output`` and report what it does. Raises nothing: a failure is the report's ``error``."""
    output_dir = Path(output_dir)
    report = _new_report(output.format.value, str(output.entrypoint))
    try:
        if output.format == SceneFormat.MJCF:
            check_files(output.resolve(output_dir), output_dir)
        # A harness probes in its own process, again after each change, and Python remembers each
        # folder's file list until the folder's modification time changes. A module written in the
        # same clock tick as an earlier failed import would otherwise stay unfound.
        importlib.invalidate_caches()
        with open_output(output, output_dir, pipeline) as simulation:
            _exercise(simulation, report)
    except Exception as exc:  # the harness's code or its simulator: whatever it raises is the reason
        report["error"] = f"{report.pop('_stage')}: {type(exc).__name__}: {exc}"
    report.pop("_stage", None)
    return report


def probe_live(sim, joints: list[str] | None, entrypoint: str = "scene.py") -> dict:
    """Report what an already built RoboSimStudio ``sim`` does, as :func:`probe` reports an opened
    ``scene.py``. Run inside RoboSimStudio's live page (``ctl eval``), on the scene the page built
    from the same file the same way, so a harness checks its scene without building a second copy
    of it, with a second renderer, beside the page's. The page's ``sim`` is stepped and left as the
    probe left it; it is not closed. Raises nothing: a failure is the report's ``error``."""
    from .robosimstudio import RoboSimStudioSimulation

    report = _new_report(SceneFormat.ROBOSIMSTUDIO.value, entrypoint)
    try:
        _exercise(RoboSimStudioSimulation(sim, None if joints is None else [str(j) for j in joints]),
                  report)
    except Exception as exc:  # RoboSimStudio or the scene: whatever it raises is the reason
        report["error"] = f"{report.pop('_stage')}: {type(exc).__name__}: {exc}"
    report.pop("_stage", None)
    return report


def _new_report(format_: str, entrypoint: str) -> dict:
    return {"format": format_, "entrypoint": entrypoint, "steps": 0, "step_s": STEP_S,
            "_stage": "the scene did not open"}


def _exercise(simulation, report: dict) -> None:
    """Observe ``simulation``, hold it still for :data:`STEPS` steps and serialize its scoring
    state, recording the facts in ``report``. Its ``_stage`` names what a raise would interrupt."""
    report["_stage"] = "the simulation failed"
    report["joints"] = [str(name) for name in simulation.joints]
    start = float(simulation.time_s)
    first = simulation.observe()
    facts = _facts(first)
    report["observations"] = [{"step": 0, **facts}]
    if facts["finite"] and facts["type"] == "Observation":
        hold = Action(joint_position=list(first.joint_position),
                      gripper_close=float(first.gripper_close))
        for step in range(1, STEPS + 1):
            simulation.step(hold, STEP_S)
            report["steps"] = step
            later = _facts(simulation.observe())
            if later != facts or step == STEPS:
                report["observations"].append({"step": step, **later})
            if later != facts:
                break
    report["simulated_s"] = round(float(simulation.time_s) - start, 9)
    try:
        json.dumps(simulation.scoring_state(), allow_nan=False)
        report["scoring_state"] = "json"
    except (TypeError, ValueError) as exc:
        report["scoring_state"] = f"not JSON without NaN: {exc}"


def _observation(facts: dict, joints: list[str]) -> None:
    when = "at the start" if facts["step"] == 0 else f"after {facts['step']} steps"
    if facts.get("type") != "Observation":
        raise ContractError(f"{when}, observe() returned {facts.get('type')}, not an Observation")
    if not facts["cameras"] or not all(facts["cameras"]):
        raise ContractError(f"{when}, the observation has no images from named cameras")
    for name, image in facts["cameras"].items():
        shape = image["shape"]
        if len(shape) != 3 or shape[2] != 3 or 0 in shape or image["dtype"] != "uint8":
            raise ContractError(f"{when}, camera {name!r} gave an image of shape {tuple(shape)} and "
                                f"type {image['dtype']}; it must be (height, width, 3) uint8")
    if facts["joints"] != len(joints):
        raise ContractError(f"{when}, the observation has {facts['joints']} joint positions for "
                            f"the {len(joints)} joints the scene drives")
    if not facts["finite"]:
        raise ContractError(f"{when}, the observed joint positions or gripper closure are not finite")


def judge(report: dict, *, joint_names: list[str]) -> dict:
    """Apply the contract to a :func:`probe` report. Returns what was found; raises
    :class:`ContractError` with what to change."""
    if "error" in report:
        raise ContractError(report["error"])
    joints = list(report["joints"])
    expected = list(joint_names)
    if (joints[:len(expected)] != expected or len(set(joints)) != len(joints)
            or GRIPPER_ACTUATOR in joints):
        raise ContractError(
            f"the scene's joints must start with {expected} in that order, optionally followed by "
            f"the robot's other joints, each once and none named {GRIPPER_ACTUATOR!r}; it drives "
            f"{joints}")
    observations = report["observations"]
    for facts in observations:
        _observation(facts, joints)
    first, last = observations[0], observations[-1]
    if {k: v for k, v in last.items() if k != "step"} != {k: v for k, v in first.items() if k != "step"}:
        raise ContractError(f"after {last['step']} steps the observation changed from "
                            f"{first['cameras']} to {last['cameras']}")
    if report["steps"] < STEPS:
        raise ContractError(f"the scene held still for only {report['steps']} of {STEPS} steps")
    if not report["simulated_s"] > 0:
        raise ContractError(f"time_s did not advance over {STEPS} steps of {report['step_s']} s")
    if report["scoring_state"] != "json":
        raise ContractError(f"scoring_state() is {report['scoring_state']}")
    return {"format": report["format"], "entrypoint": report["entrypoint"], "joints": joints,
            "cameras": sorted(first["cameras"]), "steps_checked": report["steps"],
            "simulated_s": report["simulated_s"]}


def load_scene(scene: Path, output_dir: Path):
    """Compile an MJCF ``scene`` into a ``mujoco.MjModel`` once its files are checked to be inside
    ``output_dir``. A harness's own MuJoCo tools load a scene here."""
    import mujoco

    try:
        check_files(scene, output_dir)
    except ValueError as exc:
        raise ContractError(str(exc)) from exc
    try:
        return mujoco.MjModel.from_xml_path(str(scene))
    except Exception as exc:  # MuJoCo raises ValueError, and occasionally other types, on bad XML
        raise ContractError(f"the scene does not compile: {exc}") from exc


def check_output(output: PipelineOutput, output_dir: Path, *, joint_names: list[str],
                 pipeline: object | None = None) -> dict:
    """Probe ``output`` and judge the report, in this process. ``pipeline`` is the pipeline that
    built it, which only the adapter format needs, to open its scene. Raises :class:`ContractError`."""
    return judge(probe(output, Path(output_dir), pipeline), joint_names=joint_names)
