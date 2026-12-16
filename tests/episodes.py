"""Episode directories for the tests, written as EPISODE.md describes them, and a two-joint arm."""
import json
import struct
from pathlib import Path

import numpy as np


def write_episode(directory: Path, *, joints: list[dict], channels: list[dict] = (),
                  cameras: dict[str, bytes] | None = None, clock: str = "declared",
                  rate_hz: float = 10.0, samples: int | None = None, instruction: str | None = "wave",
                  embodiment_cameras: list[dict] | None = None) -> Path:
    """Write an episode directory. Each channel is ``{"role", "limb", "keys", "values", ...}``
    (``quantity`` defaults to position, ``values`` is (samples, len(keys)))."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    directory.mkdir(parents=True)
    cameras = {} if cameras is None else cameras
    (directory / "cameras").mkdir()
    for name, data in cameras.items():
        (directory / "cameras" / f"{name}.mp4").write_bytes(data)
    telemetry = None
    if channels:
        count = samples or len(channels[0]["values"])
        if clock == "none":
            axis = pa.field("frame_index", pa.int64()), pa.array(np.arange(count), pa.int64())
        elif clock == "measured":
            axis = pa.field("t_s", pa.float64()), pa.array(np.arange(count) / rate_hz + 0.001 * np.arange(count))
        else:
            axis = pa.field("t_s", pa.float64()), pa.array(np.arange(count) / rate_hz)
        fields, columns = [axis[0]], [axis[1]]
        for index, channel in enumerate(channels):
            values = np.asarray(channel["values"], dtype=float)
            meta = {"role": channel["role"], "quantity": channel.get("quantity", "position"),
                    "limb": channel["limb"], "component_keys": list(channel["keys"]),
                    "units": channel.get("units"), "command_convention": channel.get("convention"),
                    "namespace": None, "reference_frame": None}
            kind = pa.list_(pa.float64(), len(channel["keys"]))
            fields.append(pa.field(f"channel_{index:04d}", kind,
                                   metadata={b"momentum.telemetry_channel": json.dumps(meta).encode()}))
            columns.append(pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), len(channel["keys"])))
        table_meta = {"schema_version": 1, "clock_quality": clock,
                      "sample_rate_hz": rate_hz if clock == "declared" else None}
        schema = pa.schema(fields, metadata={b"momentum.canonical_telemetry": json.dumps(table_meta).encode()})
        pq.write_table(pa.Table.from_arrays(columns, schema=schema), directory / "telemetry.parquet")
        telemetry = "telemetry.parquet"
    manifest = {
        "format": "momentum-real2sim-episode-v1", "instruction": instruction, "outcome": "success",
        "embodiment": {"id": "robot", "name": "Robot", "joints": joints,
                       "cameras": embodiment_cameras if embodiment_cameras is not None
                       else [{"name": name, "mount": "base"} for name in cameras]},
        "telemetry": telemetry,
        "cameras": {name: f"cameras/{name}.mp4" for name in cameras},
    }
    (directory / "episode.json").write_text(json.dumps(manifest, indent=2))
    return directory


def shaped_episode(directory: Path, limbs: dict[str, int], cameras: list[str], samples: int = 4) -> Path:
    """An episode whose joints are ``limbs`` (limb -> joint count, joints named <limb>_j<n>), each
    limb's measured positions one channel, and one placeholder video per camera."""
    joints, channels = [], []
    for limb, count in limbs.items():
        keys = [f"{limb}_j{n}" for n in range(count)]
        joints += [{"limb": limb, "id": key, "unit": "rad"} for key in keys]
        channels.append({"role": "measured", "limb": limb, "keys": keys,
                         "values": np.linspace(0, 0.1, samples * count).reshape(samples, count)})
    return write_episode(directory, joints=joints, channels=channels,
                         cameras={name: b"video" for name in cameras})


# A two-joint arm whose upper link is a mesh named the way ROS packages name them.
URDF = """<robot name="arm">
  <link name="base"/>
  <link name="upper"><inertial><mass value="1"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><mesh filename="package://arm/meshes/part.stl"/></geometry></collision></link>
  <link name="lower"><inertial><mass value="1"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="shoulder" type="revolute"><parent link="base"/><child link="upper"/><axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
  <joint name="elbow" type="revolute"><parent link="upper"/><child link="lower"/><axis xyz="0 1 0"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
</robot>"""

# The arm above as a model would convert it, its mesh read from the robot/ folder beside the scene.
ROBOT_BODIES = (
    '<body name="upper"><joint name="shoulder" type="hinge" axis="0 0 1" range="-1 1"/>'
    '<inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/><geom type="mesh" mesh="part"/>'
    '<body name="lower"><joint name="elbow" type="hinge" axis="0 1 0" range="-1 1"/>'
    '<inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/></body></body>')


def scene_xml(actuators='<position name="shoulder" joint="shoulder" kp="10"/>'
                        '<position name="elbow" joint="elbow" kp="10"/>',
              camera='<camera name="top" pos="1 0 1" xyaxes="0 1 0 -1 0 1"/>'):
    return (f'<mujoco><compiler angle="radian"/><asset><mesh name="part" file="robot/meshes/part.stl"/></asset><worldbody>{camera}'
            f'<geom type="plane" size="1 1 0.1"/>{ROBOT_BODIES}</worldbody>'
            f'<actuator>{actuators}</actuator></mujoco>')


def write_robot(robot: Path) -> Path:
    """The arm as robot/robot.urdf with its mesh in robot/meshes/; returns the URDF."""
    (robot / "meshes").mkdir(parents=True)
    triangles = [((0, 0, 0), (.1, 0, 0), (0, .1, 0)), ((0, 0, 0), (0, 0, .1), (.1, 0, 0)),
                 ((0, 0, 0), (0, .1, 0), (0, 0, .1)), ((.1, 0, 0), (0, 0, .1), (0, .1, 0))]
    (robot / "meshes/part.stl").write_bytes(
        b"\0" * 80 + struct.pack("<I", len(triangles)) + b"".join(
            struct.pack("<3f", 0, 0, 0) + b"".join(struct.pack("<3f", *v) for v in t) + b"\0\0"
            for t in triangles))
    (robot / "robot.urdf").write_text(URDF)
    return robot / "robot.urdf"


def arm_episode(directory: Path) -> Path:
    """The arm's episode: one camera, two samples at 10 Hz."""
    return write_episode(directory, joints=[{"limb": "arm", "id": "shoulder"}, {"limb": "arm", "id": "elbow"}],
                         channels=[{"role": "measured", "limb": "arm", "keys": ["shoulder", "elbow"],
                                    "units": ["rad", "rad"], "values": [[0.0, 0.1], [0.2, 0.3]]}],
                         cameras={"top": b"video"})
