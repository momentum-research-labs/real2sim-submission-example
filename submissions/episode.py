"""Read an episode directory (``PipelineInput.episode``), as EPISODE.md describes it.

    episode = read_episode(inputs.episode)
    episode.joint_names        # the recorded joints, in episode order
    episode.cameras            # camera name -> its video
    positions = joint_positions(episode)   # each joint's recorded positions over time, or None

The smallest reader the examples need: ``episode.json``, the camera videos, and the telemetry's
channels. :func:`joint_positions` picks out each joint's positions in episode order. It needs
pyarrow, which a pipeline that reads telemetry lists among its own dependencies. A pipeline is free
to read the directory any other way.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "momentum-real2sim-episode-v1"
MANIFEST = "episode.json"
#: Where a telemetry column's description is, in its Parquet field metadata.
CHANNEL_METADATA = b"momentum.telemetry_channel"
#: Where the table's clock is, in its Parquet schema metadata.
TABLE_METADATA = b"momentum.canonical_telemetry"


class EpisodeError(ValueError):
    """The directory is not an episode this module can read."""


@dataclass(frozen=True)
class Channel:
    """One telemetry column: one quantity of one limb, ``values[sample, component]``."""

    role: str                            # measured, commanded or control
    quantity: str                        # position, velocity, torque, pose, wrench
    limb: str
    component_keys: tuple[str, ...]      # for a joint channel, the limb's joint ids in order
    units: tuple[str, ...] | None
    command_convention: str | None       # absolute or delta, for commanded channels
    values: np.ndarray                   # (samples, components)


@dataclass(frozen=True)
class Telemetry:
    """The telemetry table. ``times_s`` is set when the recording measured its clock; a declared
    clock gives ``sample_rate_hz`` instead; a recording with no clock gives neither."""

    times_s: np.ndarray | None
    sample_rate_hz: float | None
    channels: tuple[Channel, ...]

    @property
    def sample_count(self) -> int:
        return int(self.channels[0].values.shape[0]) if self.channels else 0

    def seconds(self) -> np.ndarray | None:
        """Each sample's time from the start, from the measured clock or the declared rate."""
        if self.times_s is not None and len(self.times_s):
            return np.asarray(self.times_s, dtype=float)
        if self.sample_rate_hz:
            return np.arange(self.sample_count) / float(self.sample_rate_hz)
        return None


@dataclass(frozen=True)
class Episode:
    """An episode directory as a pipeline sees it."""

    path: Path
    instruction: str | None
    outcome: str | None
    embodiment: dict[str, Any]
    telemetry: Telemetry | None
    cameras: dict[str, Path]

    @property
    def joint_names(self) -> list[str]:
        """The robot's joints in episode order: the order of ``Action.joint_position``."""
        return [str(joint["id"]) for joint in self.embodiment.get("joints", [])]


def _inside(directory: Path, relative: object, label: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise EpisodeError(f"{label} must be a relative path")
    path = (directory / relative).resolve()
    if not path.is_relative_to(directory.resolve()) or not path.is_file():
        raise EpisodeError(f"{label} {relative!r} is not a file inside the episode")
    return path


def read_telemetry(path: Path) -> Telemetry:
    """Read ``telemetry.parquet``: its clock and every channel."""
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    clock = json.loads((table.schema.metadata or {}).get(TABLE_METADATA, b"{}"))
    quality = clock.get("clock_quality")
    times = None
    if quality == "measured":
        times = table.column(0).combine_chunks().to_numpy(zero_copy_only=False).astype(float)
    rate = clock.get("sample_rate_hz") if quality == "declared" else None
    channels = []
    for field in list(table.schema)[1:]:
        meta = json.loads((field.metadata or {}).get(CHANNEL_METADATA, b"{}"))
        keys = tuple(str(key) for key in meta.get("component_keys", ()))
        values = table.column(field.name).combine_chunks().flatten().to_numpy(zero_copy_only=False)
        channels.append(Channel(
            role=meta.get("role"), quantity=meta.get("quantity"), limb=meta.get("limb"),
            component_keys=keys, units=tuple(meta["units"]) if meta.get("units") else None,
            command_convention=meta.get("command_convention"),
            values=np.asarray(values, dtype=float).reshape(len(table), len(keys))))
    return Telemetry(times_s=times, sample_rate_hz=float(rate) if rate else None,
                     channels=tuple(channels))


def read_episode(directory: Path) -> Episode:
    """Read the episode directory at ``directory``. Raises :class:`EpisodeError` for one that is
    not a ``momentum-real2sim-episode-v1`` directory."""
    directory = Path(directory)
    try:
        manifest = json.loads((directory / MANIFEST).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise EpisodeError(f"{directory / MANIFEST} is unreadable: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise EpisodeError(f"{directory / MANIFEST} is not a {FORMAT} manifest")
    embodiment = manifest.get("embodiment")
    if not isinstance(embodiment, dict):
        raise EpisodeError("episode.json has no embodiment")
    cameras = manifest.get("cameras")
    if not isinstance(cameras, dict):
        raise EpisodeError("episode.json cameras must map camera names to files")
    telemetry_file = manifest.get("telemetry")
    return Episode(
        path=directory,
        instruction=manifest.get("instruction"),
        outcome=manifest.get("outcome"),
        embodiment=embodiment,
        telemetry=(read_telemetry(_inside(directory, telemetry_file, "telemetry"))
                   if telemetry_file is not None else None),
        cameras={str(name): _inside(directory, file, f"camera {name}")
                 for name, file in cameras.items()},
    )


@dataclass(frozen=True)
class JointPositions:
    """The recorded joints' positions, one column per joint in episode order."""

    times: np.ndarray               # (samples,) seconds from the start
    targets: np.ndarray             # (samples, joints): the absolute commands, else the measured positions
    measured: np.ndarray | None     # (samples, joints)
    units: list[str | None]
    commanded: bool                 # targets are recorded commands, not measured positions


def joint_positions(episode: Episode) -> JointPositions | None:
    """Each joint's recorded positions, in episode order, or None when the episode lacks a clock or
    a position channel for some joint.

    The targets follow EPISODE.md's rule: the ``commanded`` positions when every joint has an
    absolute command (a ``delta`` command is a step, not a position to drive toward), otherwise the
    ``measured`` ones."""
    telemetry = episode.telemetry
    if telemetry is None:
        return None
    times = telemetry.seconds()
    if times is None:
        return None
    joints = episode.embodiment.get("joints", [])

    def positions(role: str) -> np.ndarray | None:
        columns = []
        for joint in joints:
            for channel in telemetry.channels:
                if (channel.role == role and channel.quantity == "position"
                        and channel.limb == joint.get("limb") and str(joint["id"]) in channel.component_keys
                        and (role != "commanded" or channel.command_convention == "absolute")):
                    columns.append(channel.values[:, channel.component_keys.index(str(joint["id"]))])
                    break
            else:
                return None
        return np.stack(columns, axis=1) if columns else None

    measured, commanded = positions("measured"), positions("commanded")
    targets = commanded if commanded is not None else measured
    if targets is None:
        return None
    return JointPositions(times=times, targets=targets, measured=measured,
                          units=[joint.get("unit") for joint in joints], commanded=commanded is not None)
