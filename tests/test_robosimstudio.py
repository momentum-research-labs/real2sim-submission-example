"""RoboSimStudioSimulation against a stand-in for RoboSimStudio's Sim: the scene file, joint order,
holding, stepping, rendering and closing. RoboSimStudio itself needs a GPU and is not installed here."""
import json
import tempfile
import textwrap
import unittest
from pathlib import Path

from submissions import Action, PipelineOutput, SceneFormat, open_output
from submissions.robosimstudio import open_robosimstudio

FAKE = '''
import numpy as np


class Array:
    """Like a Warp array on the GPU: no item indexing, so np.asarray fails; .numpy() copies."""
    def __init__(self, values, dtype=float):
        self.values = np.asarray(values, dtype=dtype)
    def numpy(self):
        return self.values.copy()
    def __len__(self):
        return len(self.values)
    def __getitem__(self, index):
        raise RuntimeError("Item indexing is not supported on wp.array objects")

class Model:
    # A free base (7 coordinates), two arm joints, one finger.
    joint_label = ["robot/base", "robot/shoulder", "robot/elbow", "robot/finger"]
    joint_q_start = Array([0, 7, 8, 9], dtype=np.int32)
    body_label = ["robot/base", "robot/upper", "", "cube"]

class Ik:
    arm_coords = [7, 8]
    def set_joint_targets(self, values, target):
        target.values[self.arm_coords] = values

class Gripper:
    span = 0.08
    command = 0.0
    def apply(self, target):
        target.values[9] = self.command
    def width(self, state):
        return self.span * (1 - state.joint_q.values[9])

class Embodiment:
    iks = {"arm": Ik()}
    grippers = {"hand": Gripper()}

class Scene:
    embodiment = Embodiment()

class Camera:
    def __init__(self, name):
        self.name = name

class State:
    def __init__(self):
        self.joint_q = Array([0, 0, 0, 1, 0, 0, 0, 0.3, -0.2, 0])
        self.body_q = Array(np.tile([0, 0, 0, 0, 0, 0, 1.0], (4, 1)))

class Control:
    def __init__(self, q):
        self.joint_target_q = Array(q)

class FakeSim:
    def __init__(self, cameras=("top",), **build):
        self.build = build
        self.model, self.scene, self.state = Model(), Scene(), State()
        self.control = Control(self.state.joint_q.values.copy())
        self.cameras = tuple(Camera(name) for name in cameras)
        self.time, self.steps, self.closed = 0.0, 0, False
    def sync(self):
        return self
    def run(self, count=1):
        for _ in range(count):
            self.time += 0.02
            self.steps += 1
            self.state.joint_q.values[7:10] = self.control.joint_target_q.values[7:10]
        return self
    def render(self, camera=None):
        return {"rgb": np.full((4, 6, 4), 90, dtype=np.uint8)}
    def close(self):
        self.closed = True

class FakeScene:
    def build(self, **kwargs):
        return FakeSim(**kwargs)
'''

class RoboSimStudioSimulationTest(unittest.TestCase):
    def scene(self, body: str) -> Path:
        folder = Path(tempfile.mkdtemp())
        (folder / "fake_rss.py").write_text(FAKE)
        (folder / "scene.py").write_text(textwrap.dedent(body))
        return folder / "scene.py"

    def test_it_drives_the_arm_joints_and_holds_those_an_action_leaves_out(self):
        path = self.scene("from fake_rss import FakeSim\nsim = FakeSim()\n")
        with open_robosimstudio(path) as simulation:
            self.assertEqual(simulation.joints, ["shoulder", "elbow"])
            first = simulation.observe()
            self.assertEqual(first.joint_position, [0.3, -0.2])
            self.assertEqual(first.images["top"].shape, (4, 6, 3))
            simulation.step(Action(joint_position=[0.5], gripper_close=1.0), 0.1)
            self.assertAlmostEqual(simulation.time_s, 0.1)
            moved = simulation.observe()
            self.assertEqual(moved.joint_position, [0.5, -0.2])
            self.assertAlmostEqual(moved.gripper_close, 1.0)
            simulation.step(Action(joint_position=[], gripper_close=0.0), 0.02)
            self.assertAlmostEqual(simulation.time_s, 0.12)
            state = simulation.scoring_state()
            self.assertEqual(json.loads(json.dumps(state)), state)
            self.assertEqual(sorted(state["poses_xyzw"]), ["base", "cube", "upper"])
            sim = simulation.sim
        self.assertTrue(sim.closed)

    def test_joints_follow_the_scenes_order_and_a_scene_is_built_with_its_build_arguments(self):
        path = self.scene("""
            from fake_rss import FakeScene
            scene = FakeScene()
            BUILD = {"cameras": ("wrist", "top")}
            JOINTS = ["elbow", "shoulder"]
        """)
        with open_robosimstudio(path) as simulation:
            self.assertEqual(simulation.sim.build, {"control_mode": "joint_position"}, "BUILD gave the cameras")
            self.assertEqual(simulation.joints, ["elbow", "shoulder"])
            self.assertEqual(simulation.observe().joint_position, [-0.2, 0.3])
            self.assertEqual(sorted(simulation.observe().images), ["top", "wrist"])

    def test_a_scene_it_cannot_drive_is_refused(self):
        cases = {
            "no scene": "x = 1\n",
            "an unknown joint": "from fake_rss import FakeSim\nsim = FakeSim()\nJOINTS = ['wrist']\n",
            "no camera": "from fake_rss import FakeSim\nsim = FakeSim(cameras=())\n",
        }
        for name, body in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                with open_robosimstudio(self.scene(body)):
                    pass

    def test_open_output_opens_it(self):
        path = self.scene("from fake_rss import FakeSim\nsim = FakeSim()\n")
        output = PipelineOutput(SceneFormat.ROBOSIMSTUDIO, Path(path.name))
        with open_output(output, path.parent) as simulation:
            self.assertEqual(simulation.joints, ["shoulder", "elbow"])
            with self.assertRaises(ValueError):
                simulation.step(Action(joint_position=[0, 0, 0], gripper_close=0), 0.02)

if __name__ == "__main__":
    unittest.main()
