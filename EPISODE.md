# The episode directory

`PipelineInput.episode` is a directory holding one recorded episode. Momentum converts every
source it accepts (LeRobot, MCAP and others) into this layout before your pipeline runs, so your
pipeline reads only this. Treat the directory as read-only.

```text
episode/
  episode.json             what the episode is and where everything else is
  telemetry.parquet        the robot's recorded joint values over time
  cameras/<camera>.mp4     one video per camera
```

Open `episode.json` first: it names every other file, so read paths from it rather than assuming
them. Every path in it is relative to the episode directory and stays inside it.

[`submissions.episode`](submissions/episode.py) reads this directory, and the
[worked examples](README.md#worked-examples) use it.

## `episode.json`

```json
{
  "format": "momentum-real2sim-episode-v1",
  "instruction": "put the can in the bowl",
  "outcome": "success",
  "embodiment": {
    "id": "…",
    "name": "Two-arm cell",
    "joints": [
      {"limb": "left_arm", "id": "left_joint1", "label": "Left shoulder", "unit": "rad"},
      {"limb": "left_arm", "id": "left_joint2", "label": "Left elbow", "unit": "rad"},
      {"limb": "left_gripper", "id": "left_gripper", "label": "Left gripper", "unit": "m"}
    ],
    "cameras": [
      {"name": "cam_overhead", "mount": "base"},
      {"name": "cam_wrist_left", "mount": "left_wrist"}
    ]
  },
  "telemetry": "telemetry.parquet",
  "cameras": {"cam_overhead": "cameras/cam_overhead.mp4", "cam_wrist_left": "cameras/cam_wrist_left.mp4"}
}
```

| Key | Contents |
| --- | --- |
| `format` | Always `momentum-real2sim-episode-v1` for this layout. Refuse a value you do not know. |
| `instruction` | What the robot was asked to do, or `null`. |
| `outcome` | How the episode ended as recorded, such as `success`, or `null`. |
| `embodiment.joints` | The robot's joints, **in episode order**. This order is the order of `Action.joint_position`, of `Observation.joint_position`, and of a `SceneFormat.MJCF` scene's actuators. `id` is the joint's name (the URDF's joint name when Momentum built the Embodiment from your URDF). `limb` groups joints that move together. `unit` is `rad`, `m`, `mm` or `1` (a unitless value such as a normalized gripper), or absent. `label` is a human name and may be absent. |
| `embodiment.cameras` | Each camera's `name` and where it is `mount`ed: `base`, `left_wrist` or `right_wrist`. Each mount appears at most once. |
| `telemetry` | The telemetry file, or `null` when the episode has no telemetry. |
| `cameras` | Camera name to its video. The names are the names in `embodiment.cameras`. A camera listed in the Embodiment may have no video. |

## `telemetry.parquet`

One row per sample, in time order. The first column is the time axis; every other column is one
**channel**: one quantity of one limb, such as the measured positions of the left arm.

| Column | Type | Contents |
| --- | --- | --- |
| `t_s` | float64 | Seconds since the episode's first sample. |
| `frame_index` | int64 | Present instead of `t_s` when the source recorded no time: the source's frame numbers. |
| `channel_0000`, `channel_0001`, … | fixed-size list of float64 | One channel. Each row holds one value per component, in the order of the channel's `component_keys`. |

What a channel holds is in its Parquet **field metadata**, under the key
`momentum.telemetry_channel`, as JSON:

```json
{"role": "measured", "quantity": "position", "limb": "left_arm",
 "component_keys": ["left_joint1", "left_joint2"], "units": ["rad", "rad"],
 "command_convention": null, "namespace": null, "reference_frame": null}
```

| Field | Values |
| --- | --- |
| `role` | `measured` (what the robot did), `commanded` (what it was told to do), or `control` (a source's own control signal). |
| `quantity` | `position`, `velocity` or `torque` for joints; `pose` (`x y z qw qx qy qz`) or `wrench` (`fx fy fz mx my mz`) in Cartesian space. |
| `limb` | The limb the channel belongs to. |
| `component_keys` | What each value in a row is. |
| `units` | One unit per component, or `null` when the source did not establish them. |
| `command_convention` | For `commanded` channels: `absolute` targets or `delta` changes. `null` otherwise. |
| `namespace` | Set on a source-specific channel that has no standard meaning. You can skip these. |
| `reference_frame` | For `pose` and `wrench`, the frame they are expressed in, when known. |

The table's own metadata, under `momentum.canonical_telemetry`, records `schema_version`,
`clock_quality` (`measured`, `declared` or `none`) and `sample_rate_hz`.

### Mapping channels to the Embodiment's joints

For every joint channel (`quantity` is `position`, `velocity` or `torque`):

- its `limb` is a `limb` in `embodiment.joints`, and
- its `component_keys` are exactly the `id`s of that limb's joints, in the same order as in
  `embodiment.joints`, and its `units` are theirs.

So the recorded value of joint `j` at row `r` is
`channel[r][component_keys.index(j)]` in the `measured` `position` channel whose `limb` is `j`'s
limb. The recorded actions are the `commanded` `position` channels, when the source recorded them;
otherwise replay the `measured` positions. `pose` and `wrench` channels are not joints and follow no
Embodiment order.

Reading it needs only pyarrow:

```python
import json
import pyarrow.parquet as pq

table = pq.read_table(episode / "telemetry.parquet")
time = table.column(0).to_numpy()
for field in list(table.schema)[1:]:
    channel = json.loads(field.metadata[b"momentum.telemetry_channel"])
    values = table.column(field.name).combine_chunks().flatten().to_numpy()
    values = values.reshape(len(table), len(channel["component_keys"]))
    # values[:, i] is channel["component_keys"][i] over time
```

## `cameras/`

One video per camera, as the source recorded it (usually H.264 MP4). Read frames with any video
library, for example
`ffmpeg -ss <seconds> -i cameras/cam_overhead.mp4 -frames:v 1 frame.jpg`.
