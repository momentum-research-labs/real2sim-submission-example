"""Drive an MJCF scene with the recorded joint positions, as the harness's tools and its
side-by-side video do.

Each recorded sample becomes the targets of the scene's first actuators, one per recorded joint in
episode order, and physics runs to the next sample. A recorded command holds from its sample to the
next; a measured position is where the joint was, so each interval drives toward the next sample's
position. Tracking error is measured against the measured positions when the recording has them.
"""
from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
from submissions.episode import JointPositions

#: Simulated seconds a replay covers at most, and wall seconds the model's tool call may take.
MAX_REPLAY_S = 600.0
MAX_REPLAY_WALL_S = 120.0


class ReplayError(Exception):
    """The scene cannot be replayed: the message says why."""


def replay(model, joint_names: list[str], positions: JointPositions | None, until: float | None = None,
           on_sample: Callable[[int, object], None] | None = None,
           wall_limit_s: float | None = MAX_REPLAY_WALL_S) -> dict:
    """Replay ``positions`` through the ``mujoco.MjModel`` ``model`` from the recorded first
    position, up to ``until`` seconds (None: the whole recording). Calls ``on_sample(index, data)``
    at each sample reached. Returns the ``MjData`` as ``data``, and the tracking error per joint.
    ``wall_limit_s`` bounds a model's tool call; a person's script that renders every frame passes
    ``None``."""
    import mujoco

    data = mujoco.MjData(model)
    rec = positions
    if rec is None:
        mujoco.mj_forward(model, data)
        return {"data": data, "tracking": None,
                "note": "the episode has no clocked joint positions to replay"}
    try:
        addresses = [model.joint(name).qposadr[0] for name in joint_names]
    except KeyError as exc:
        raise ReplayError(f"the scene has no joint {exc}") from exc
    if model.nu < len(joint_names):
        raise ReplayError(f"the scene has {model.nu} actuators; the recording drives "
                          f"{len(joint_names)}, one per joint in order")
    start = rec.measured[0] if rec.measured is not None else rec.targets[0]
    data.qpos[addresses] = start
    mujoco.mj_forward(model, data)
    end = min(rec.times[-1], MAX_REPLAY_S if until is None else min(until, MAX_REPLAY_S))
    simulated = []
    unstable_at = None
    started = time.monotonic()
    for index, at in enumerate(rec.times):
        if at > end + 1e-9:
            break
        simulated.append(data.qpos[addresses].copy())
        if on_sample is not None:
            on_sample(index, data)
        # A command holds until the next one; a measured position is where the joint was, so
        # the interval drives toward where it is next.
        ahead = 0 if rec.commanded else 1
        data.ctrl[:len(addresses)] = rec.targets[min(index + ahead, len(rec.times) - 1)]
        if index + 1 < len(rec.times):
            steps = max(1, round((rec.times[index + 1] - at) / model.opt.timestep))
            mujoco.mj_step(model, data, nstep=steps)
        if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
            unstable_at = float(at)
            break
        if wall_limit_s is not None and time.monotonic() - started > wall_limit_s:
            raise ReplayError(f"replaying took longer than {wall_limit_s:.0f} s; "
                              "simplify the scene or lengthen its timestep")
    reference = rec.measured if rec.measured is not None else rec.targets
    gap = np.abs(np.asarray(simulated) - reference[:len(simulated)])
    tracking = {name: {"rms": round(float(np.sqrt(np.mean(gap[:, i] ** 2))), 5),
                       "max": round(float(gap[:, i].max()), 5), "unit": rec.units[i]}
                for i, name in enumerate(joint_names)} if len(simulated) else {}
    return {"data": data, "tracking": tracking, "samples": len(simulated),
            "replayed_s": round(float(rec.times[len(simulated) - 1]), 3) if simulated else 0.0,
            "unstable_at_s": unstable_at,
            "against": "measured" if rec.measured is not None else "the targets"}
