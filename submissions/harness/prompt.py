"""The model's first message: the robot, the episode, the limits and a few frames from each camera.

    content = first_message(urdf, robot_dir, episode, limits, frames_per_camera=3)

The robot's files are listed relative to ``robot_dir``, the copy of the robot's folder in the output
folder, where the scene refers to them. The episode is summarized, not sent whole: what the robot was
asked to do, how it ended, the joints in order, the cameras and where they are mounted, and for each
telemetry channel each component's first, last, lowest and highest value.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from ..episode import Episode
from .loop import Limits
from .video import jpeg_frames


def telemetry_summary(episode: Episode) -> dict:
    """The recorded telemetry in brief: its length and each channel's range."""
    telemetry = episode.telemetry
    if telemetry is None:
        return {"telemetry": None}
    if telemetry.times_s is not None and len(telemetry.times_s):
        duration = float(telemetry.times_s[-1] - telemetry.times_s[0])
    elif telemetry.sample_rate_hz:
        duration = telemetry.sample_count / telemetry.sample_rate_hz
    else:
        duration = None
    channels = []
    for channel in telemetry.channels:
        values = channel.values
        channels.append({
            "role": channel.role, "quantity": channel.quantity, "limb": channel.limb,
            "units": list(channel.units) if channel.units else None,
            "components": {
                key: {"start": round(float(values[0, i]), 4), "end": round(float(values[-1, i]), 4),
                      "min": round(float(np.nanmin(values[:, i])), 4),
                      "max": round(float(np.nanmax(values[:, i])), 4)}
                for i, key in enumerate(channel.component_keys)},
        })
    return {"samples": telemetry.sample_count, "duration_s": duration, "channels": channels}


def first_message(urdf: Path, robot_dir: Path, episode: Episode, limits: Limits,
                  frames_per_camera: int) -> list[dict]:
    """The first message's content, as Responses input parts: the URDF, the robot's files, the
    episode summary and the limits as text, then ``frames_per_camera`` frames of each camera."""
    robot_files = sorted(path.relative_to(robot_dir).as_posix()
                         for path in robot_dir.rglob("*") if path.is_file())
    text = {
        "instruction": episode.instruction,
        "outcome": episode.outcome,
        "joints_in_order": episode.joint_names,
        "cameras": {camera["name"]: camera.get("mount")
                    for camera in episode.embodiment.get("cameras", [])},
        "telemetry": telemetry_summary(episode),
    }
    content: list[dict] = [
        {"type": "input_text", "text": "Robot URDF:\n" + Path(urdf).read_text()},
        {"type": "input_text", "text": f"Robot files, under {robot_dir.name}/:\n" + "\n".join(robot_files)},
        {"type": "input_text", "text": "Episode:\n" + json.dumps(text, indent=1)},
        {"type": "input_text", "text": f"Limits: {limits.turns} turns, {limits.total_tokens} "
                                       f"tokens, {limits.seconds} seconds."},
    ]
    for name, video in sorted(episode.cameras.items()):
        for index, frame in enumerate(jpeg_frames(video, frames_per_camera)):
            content.append({"type": "input_text", "text": f"camera {name}, frame {index + 1}:"})
            content.append({"type": "input_image",
                            "image_url": "data:image/jpeg;base64," + base64.b64encode(frame).decode()})
    return content
