"""``SceneFormat.ROBOSIMSTUDIO`` opened as a ``Simulation``: a RoboSimStudio ``scene.py``.

RoboSimStudio (https://github.com/robosimstudio/robosimstudio, Apache-2.0) is not a dependency of
this package: a submission that builds RoboSimStudio scenes locks it as one of its own, and this
module only calls what the scene file gives it.

The entrypoint is a ``scene.py`` that follows RoboSimStudio's live-page contract: when it has run,
``scene`` is an ``rss.Scene``, built here with ``scene.build(control_mode="joint_position",
**BUILD)``, or it binds an already built ``sim``. Helper modules beside it are importable. On top
of that contract:

- ``JOINTS``, optional: the arm joints the scene drives, in order, by the last part of each joint's
  label. Their order is ``joints``: the recorded joints first, in episode order, then any others.
  Without it, every arm joint of the robot, arm by arm.
- The first gripper, when the robot has one, is driven with ``Action.gripper_close`` (0 open,
  1 closed).
- At least one camera. ``observe`` renders every camera the scene declares, through RoboSimStudio's
  own renderer (path traced where the GPU has ray-tracing cores).

Every joint's target starts at its position after the build, so a joint the actions leave out
holds where it started.
"""
from __future__ import annotations

import runpy
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import Action, Observation


def _host(array) -> np.ndarray:
    """A RoboSimStudio array on the host. Newton's model and state arrays are Warp arrays, which
    live on the GPU and refuse ``np.asarray`` (it falls back to indexing them item by item);
    ``.numpy()`` copies them to the host."""
    return np.asarray(array.numpy() if hasattr(array, "numpy") else array)


def _short(label: str) -> str:
    return str(label).rsplit("/", 1)[-1]


class RoboSimStudioSimulation:
    """A built RoboSimStudio scene. Use :func:`open_robosimstudio`, which closes it."""

    def __init__(self, sim, joints: list[str] | None = None):
        self.sim = sim
        model = sim.model
        starts = [int(s) for s in _host(model.joint_q_start).tolist()]
        label_of = {start: _short(label) for start, label in zip(starts, model.joint_label)}
        iks = dict(sim.scene.embodiment.iks) if sim.scene.embodiment else {}
        self._arms = []          # (ik, for each of its coordinates the index into joints, or None)
        names, coords = [], []
        for ik in iks.values():
            for coord in ik.arm_coords:
                if coord not in label_of:
                    raise ValueError(f"arm coordinate {coord} starts no joint")
                names.append(label_of[coord])
                coords.append(int(coord))
        if len(set(names)) != len(names):
            raise ValueError("two arm joints share a name: " + ", ".join(sorted(
                {n for n in names if names.count(n) > 1})))
        if joints is not None:
            unknown = [name for name in joints if name not in names]
            if unknown or len(set(joints)) != len(joints):
                raise ValueError(f"JOINTS names {', '.join(unknown) or 'a joint twice'}; "
                                 f"the arm joints are {', '.join(names)}")
            order = list(joints)
        else:
            order = names
        if not order:
            raise ValueError("the scene drives no joints: its robot has no arm")
        self._joints = order
        self._coords = np.array([coords[names.index(name)] for name in order], dtype=int)
        slot_of = {int(coord): slot for slot, coord in enumerate(self._coords)}
        self._arms = [(ik, [slot_of.get(int(coord)) for coord in ik.arm_coords]) for ik in iks.values()]
        grippers = dict(sim.scene.embodiment.grippers) if sim.scene.embodiment else {}
        self._gripper = next(iter(grippers.values()), None)
        self._cameras = [camera.name for camera in sim.cameras if camera.name]
        if not self._cameras:
            raise ValueError("the scene has no camera")
        sim.sync()
        q = _host(sim.state.joint_q).astype(float)
        self._targets = q[self._coords].copy()
        self._held = {id(ik): q[list(ik.arm_coords)].copy() for ik, _ in self._arms}
        self._period = None

    @property
    def joints(self) -> list[str]:
        return list(self._joints)

    @property
    def time_s(self) -> float:
        return float(self.sim.time)

    def _positions(self) -> list[float]:
        self.sim.sync()
        return _host(self.sim.state.joint_q).astype(float)[self._coords].tolist()

    def _gripper_close(self) -> float:
        if self._gripper is None:
            return 0.0
        span = float(getattr(self._gripper, "span", 0.0) or 0.0)
        if span > 0:
            return float(np.clip(1.0 - self._gripper.width(self.sim.state) / span, 0.0, 1.0))
        return float(self._gripper.command)

    def observe(self) -> Observation:
        images = {name: np.ascontiguousarray(np.asarray(self.sim.render(name)["rgb"])[..., :3])
                  for name in self._cameras}
        return Observation(images, self._positions(), self._gripper_close())

    def step(self, action: Action, dt_s: float) -> None:
        targets = list(action.joint_position)
        if len(targets) > len(self._joints):
            raise ValueError(f"{len(targets)} joint targets for {len(self._joints)} joints")
        if action.gripper_close and self._gripper is None:
            raise ValueError("the action closes the gripper; the robot has none")
        self._targets[:len(targets)] = targets
        control = self.sim.control.joint_target_q
        for ik, slots in self._arms:
            held = self._held[id(ik)]
            values = [self._targets[slot] if slot is not None else held[i] for i, slot in enumerate(slots)]
            ik.set_joint_targets(values, control)
        if self._gripper is not None:
            self._gripper.command = float(action.gripper_close)
            self._gripper.apply(control)
        if self._period is None:
            before = self.time_s
            self.sim.run(1)
            self._period = max(self.time_s - before, 1e-6)
            remaining = max(0, round(dt_s / self._period) - 1)
        else:
            remaining = max(1, round(dt_s / self._period))
        if remaining:
            self.sim.run(remaining)

    def scoring_state(self) -> dict:
        self.sim.sync()
        poses = _host(self.sim.state.body_q).astype(float).reshape(-1, 7)
        bodies = {_short(label): poses[i].tolist()
                  for i, label in enumerate(self.sim.model.body_label) if label}
        return {"poses_xyzw": bodies, "joint_position": self._positions(),
                "gripper_close": self._gripper_close()}


@contextmanager
def open_robosimstudio(entrypoint: Path) -> Iterator[RoboSimStudioSimulation]:
    """Run the ``scene.py`` at ``entrypoint``, build it, and close it afterwards."""
    entrypoint = Path(entrypoint).resolve()
    folder = str(entrypoint.parent)
    sys.path.insert(0, folder)
    try:
        namespace = runpy.run_path(str(entrypoint), run_name="robosimstudio_scene")
    finally:
        if sys.path and sys.path[0] == folder:
            sys.path.pop(0)
    sim = namespace.get("sim")
    if sim is None:
        scene = namespace.get("scene")
        if scene is None or not hasattr(scene, "build"):
            raise ValueError(f"{entrypoint.name} binds neither scene (an rss.Scene) nor sim")
        sim = scene.build(control_mode="joint_position", **dict(namespace.get("BUILD") or {}))
    joints = namespace.get("JOINTS")
    try:
        yield RoboSimStudioSimulation(sim, None if joints is None else [str(j) for j in joints])
    finally:
        close = getattr(sim, "close", None)
        if callable(close):
            close()
