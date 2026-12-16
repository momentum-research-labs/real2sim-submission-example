"""What the example tests share: the examples' packages on the path, a stand-in for RoboSimStudio,
and fake models.

The examples are submission projects, not packages of this repository, so their src/ folders are
put on the path here, as a job's install would put them in site-packages.
"""
import json
import sys
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
for _src in sorted(EXAMPLES.glob("*/src")):
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

#: A stand-in for RoboSimStudio's ``Sim``, written beside a ``scene.py`` that binds it as ``sim``:
#: the parts ``RoboSimStudioSimulation`` calls, without RoboSimStudio or a GPU.
FAKE_ROBOSIMSTUDIO = '''
import numpy as np


class Array:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)

    def numpy(self):
        return self.values


class Ik:
    arm_coords = [0, 1]

    def set_joint_targets(self, values, target):
        target.values[self.arm_coords] = values


class Gripper:
    span, command = 0.08, 0.0

    def apply(self, target):
        target.values[2] = self.command

    def width(self, state):
        return self.span * (1 - state.joint_q.values[2])


class Model:
    joint_label = ["arm/shoulder", "arm/elbow", "arm/finger"]
    joint_q_start = [0, 1, 2]
    body_label = ["arm/upper", "arm/lower"]


class Embodiment:
    iks, grippers = {"arm": Ik()}, {"hand": Gripper()}


class Scene:
    embodiment = Embodiment()


class Camera:
    name = "top"


class State:
    joint_q = Array([0.1, -0.2, 0.0])
    body_q = Array([[0, 0, 0, 0, 0, 0, 1], [0, 0, 0.3, 0, 0, 0, 1]])


class Control:
    joint_target_q = Array([0.1, -0.2, 0.0])


class Sim:
    model, scene, state, control, cameras, time = Model(), Scene(), State(), Control(), (Camera(),), 0.0

    def sync(self):
        return self

    def run(self, count=1):
        self.time += 0.02 * count
        self.state.joint_q.values[:] = self.control.joint_target_q.values

    def render(self, camera=None):
        return {"rgb": (np.arange(48 * 64 * 3) % 251).astype(np.uint8).reshape(48, 64, 3)}

    def close(self):
        pass
'''


#: Enough of RoboSimStudio's scene-building names for a scripted ``scene.py`` to run. Like
#: RoboSimStudio, building with ``joint_position`` control refuses arms of different widths.
FAKE_RSS_PACKAGE = FAKE_ROBOSIMSTUDIO + '''
class Scene:
    def __init__(self, **settings):
        self.added = []

    def add(self, spec):
        self.added.append(spec)

    def arms(self):
        return [arm for spec in self.added if isinstance(spec, dict) for arm in spec.get("arms", [])]

    def build(self, control_mode=None, **settings):
        if control_mode == "joint_position" and len({len(arm["joint_names"]) for arm in self.arms()}) > 1:
            raise ValueError("control_mode 'joint_position' is not among the modes this scene supports")
        return Sim()


def robot(**settings):
    return settings


ArmSpec = CameraSpec = dict
'''


def call(name: str, call_id: str, **arguments) -> dict:
    """A completed function call, as a model's response holds one."""
    return {"type": "function_call", "name": name, "call_id": call_id,
            "arguments": json.dumps(arguments), "status": "completed"}


def outputs(payload: dict) -> dict[str, dict]:
    """Each tool result sent back to the model, by call id."""
    return {item["call_id"]: json.loads(item["output"]) for item in payload["input"]
            if item.get("type") == "function_call_output"}


class Replies:
    """A model answering with fixed outputs, the last one repeated, 10 tokens each. Keeps the
    request it was last sent as ``payload``."""

    name = "replies"

    def __init__(self, *turns: list[dict]):
        self.turns, self.responses, self.payload = list(turns), 0, None

    def respond(self, payload: dict) -> dict:
        self.payload = payload
        self.responses += 1
        output = self.turns[min(self.responses, len(self.turns)) - 1]
        return {"status": "completed", "output": output, "usage": {"total_tokens": 10}}
