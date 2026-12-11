"""``SceneFormat.MJCF`` opened as a ``Simulation``: the reference the benchmark opens MuJoCo scenes with.

Needs MuJoCo: install this package with its ``mujoco`` extra. MuJoCo is imported here only, so the
rest of the interface works without it.

What a scene must have for this class to drive it, beyond compiling:

- one ``<position>`` actuator per joint it drives, named after that joint, on a hinge or slide joint
  with unit gear. Their order is ``joints``: the recorded joints first, in episode order, then any
  others;
- optionally, last, one actuator named ``gripper_close``, driven with ``Action.gripper_close``
  (0 open, 1 closed);
- at least one named camera. ``observe`` renders every named camera, at the size the scene's
  ``<visual><global offwidth offheight/>`` gives.

When the scene has keyframes it starts at the first. Every joint's target starts at the joint's
starting position, so a joint the actions leave out holds where it started.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from . import Action, Observation

GRIPPER = "gripper_close"


def _mujoco():
    try:
        import mujoco
    except ImportError as exc:
        raise ImportError("opening an MJCF scene needs MuJoCo: install "
                          "real2sim-submission-example[mujoco]") from exc
    return mujoco


class MujocoSimulation:
    """An MJCF scene, compiled and running. Use :func:`open_mjcf`, which releases its renderer."""

    def __init__(self, entrypoint: Path, resources: ExitStack):
        mujoco = _mujoco()
        self._mujoco = mujoco
        self.model = model = mujoco.MjModel.from_xml_path(str(entrypoint))
        self.data = mujoco.MjData(model)
        self._resources, self._renderer = resources, None
        names = [model.actuator(i).name for i in range(model.nu)]
        self._gripper = names[-1:] == [GRIPPER]
        driven = names[:-1] if self._gripper else names
        for index, name in enumerate(driven):
            joint = (model.joint(model.actuator_trnid[index, 0])
                     if model.actuator_trntype[index] == mujoco.mjtTrn.mjTRN_JOINT else None)
            kp = model.actuator_gainprm[index, 0]
            if (joint is None or joint.name != name
                    or int(model.jnt_type[joint.id]) not in (int(mujoco.mjtJoint.mjJNT_HINGE),
                                                             int(mujoco.mjtJoint.mjJNT_SLIDE))
                    or not np.isclose(model.actuator_gear[index, 0], 1)):
                raise ValueError(f"actuator {name!r} must drive the hinge or slide joint of the same "
                                 f"name, with unit gear; {GRIPPER!r} may only come last")
            if (model.actuator_gaintype[index] != mujoco.mjtGain.mjGAIN_FIXED
                    or model.actuator_biastype[index] != mujoco.mjtBias.mjBIAS_AFFINE
                    or kp <= 0 or not np.isclose(model.actuator_biasprm[index, 1], -kp)):
                raise ValueError(f"actuator {name!r} must be a <position> actuator")
        self._joints = driven
        self._qpos = np.array([model.jnt_qposadr[model.actuator_trnid[i, 0]]
                               for i in range(len(driven))], dtype=int)
        self._cameras = [model.camera(i).name for i in range(model.ncam) if model.camera(i).name]
        if not self._cameras:
            raise ValueError("the scene has no named camera")
        if model.nkey:
            mujoco.mj_resetDataKeyframe(model, self.data, 0)
        mujoco.mj_forward(model, self.data)
        self.data.ctrl[:len(driven)] = self.data.qpos[self._qpos]

    @property
    def joints(self) -> list[str]:
        return list(self._joints)

    @property
    def time_s(self) -> float:
        return float(self.data.time)

    def _gripper_close(self) -> float:
        if not self._gripper:
            return 0.0
        index = self.model.nu - 1
        if self.model.actuator_trntype[index] == self._mujoco.mjtTrn.mjTRN_JOINT:
            joint = self.model.actuator_trnid[index, 0]
            return float(np.clip(self.data.qpos[self.model.jnt_qposadr[joint]], 0, 1))
        return float(self.data.ctrl[index])

    def observe(self) -> Observation:
        if self._renderer is None:
            size = self.model.vis.global_
            self._renderer = self._resources.enter_context(
                self._mujoco.Renderer(self.model, height=size.offheight, width=size.offwidth))
        images = {}
        for name in self._cameras:
            self._renderer.update_scene(self.data, camera=name)
            images[name] = self._renderer.render().copy()
        return Observation(images, self.data.qpos[self._qpos].tolist(), self._gripper_close())

    def step(self, action: Action, dt_s: float) -> None:
        targets = list(action.joint_position)
        if len(targets) > len(self._joints):
            raise ValueError(f"{len(targets)} joint targets for {len(self._joints)} joints")
        if action.gripper_close and not self._gripper:
            raise ValueError(f"the action closes the gripper; the scene has no {GRIPPER!r} actuator")
        self.data.ctrl[:len(targets)] = targets
        if self._gripper:
            self.data.ctrl[self.model.nu - 1] = action.gripper_close
        steps = max(1, round(dt_s / self.model.opt.timestep))
        self._mujoco.mj_step(self.model, self.data, nstep=steps)

    def scoring_state(self) -> dict:
        model, data = self.model, self.data
        poses = {model.body(i).name: [*data.xpos[i].tolist(), *data.xquat[i, [1, 2, 3, 0]].tolist()]
                 for i in range(1, model.nbody) if model.body(i).name}
        return {"poses_xyzw": poses, "joint_position": data.qpos[self._qpos].tolist(),
                "gripper_close": self._gripper_close()}


@contextmanager
def open_mjcf(entrypoint: Path) -> Iterator[MujocoSimulation]:
    """Open the MJCF file at ``entrypoint`` as a :class:`MujocoSimulation`."""
    with ExitStack() as resources:
        yield MujocoSimulation(Path(entrypoint), resources)
