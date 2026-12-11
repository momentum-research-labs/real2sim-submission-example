"""Open built scenes as a Simulation: MJCF with the reference class, an adapter with its own."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from submissions import Action, PipelineOutput, SceneFormat, open_output

# A two-link arm whose recording covers the shoulder only, plus a gripper slide.
SCENE = """<mujoco>
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <camera name="top" pos="0 0 2"/>
    <camera pos="1 0 1"/>
    <body name="upper"><joint name="shoulder" type="hinge" axis="0 0 1"/><geom type="capsule" fromto="0 0 0 .3 0 0" size=".02"/>
      <body name="lower" pos=".3 0 0"><joint name="elbow" type="hinge" axis="0 0 1"/><geom type="capsule" fromto="0 0 0 .3 0 0" size=".02"/>
        <body name="finger" pos=".3 0 0"><joint name="finger" type="slide" axis="1 0 0" range="0 1"/><geom type="box" size=".01 .01 .01"/></body>
      </body>
    </body>
  </worldbody>
  <keyframe><key qpos="0 0.5 0"/></keyframe>
  <actuator>{actuators}</actuator>
</mujoco>"""
ACTUATORS = ('<position name="shoulder" joint="shoulder" kp="20" kv="2"/>'
             '<position name="elbow" joint="elbow" kp="20" kv="2"/>'
             '<position name="gripper_close" joint="finger" kp="20" kv="2"/>')


def write_scene(root: Path, actuators: str = ACTUATORS) -> PipelineOutput:
    (root / "scene.xml").write_text(SCENE.format(actuators=actuators))
    return PipelineOutput(SceneFormat.MJCF, Path("scene.xml"))


class MujocoSimulationTest(unittest.TestCase):
    def test_actions_drive_a_prefix_of_the_joints_and_the_rest_hold(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with open_output(write_scene(root), root) as simulation:
                self.assertEqual(simulation.joints, ["shoulder", "elbow"])
                first = simulation.observe()
                self.assertEqual(list(first.images), ["top"])
                self.assertEqual(first.images["top"].shape[2], 3)
                self.assertEqual(first.joint_position, [0.0, 0.5])
                for _ in range(50):
                    simulation.step(Action(joint_position=[0.3], gripper_close=1.0), 0.02)
                last = simulation.observe()
                self.assertAlmostEqual(simulation.time_s, 1.0)
                self.assertAlmostEqual(last.joint_position[0], 0.3, places=2)
                self.assertAlmostEqual(last.joint_position[1], 0.5, places=2)
                self.assertGreater(last.gripper_close, 0.9)
                state = json.loads(json.dumps(simulation.scoring_state(), allow_nan=False))
                self.assertEqual(set(state["poses_xyzw"]), {"upper", "lower", "finger"})

    def test_a_scene_it_cannot_drive_is_refused(self):
        for actuators, problem in [
            ('<velocity name="shoulder" joint="shoulder" kv="1"/>', "must be a <position> actuator"),
            ('<position name="arm" joint="shoulder" kp="10"/>', "joint of the same name"),
            ('<position name="gripper_close" joint="finger" kp="10"/>'
             '<position name="shoulder" joint="shoulder" kp="10"/>', "may only come last"),
        ]:
            with self.subTest(problem), TemporaryDirectory() as tmp:
                root = Path(tmp)
                with self.assertRaisesRegex(ValueError, problem):
                    with open_output(write_scene(root, actuators), root):
                        pass


class OpenOutputTest(unittest.TestCase):
    def test_an_adapter_needs_its_pipeline_and_panda10_does_not_open(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scene").mkdir()
            (root / "candidate.tar.gz").touch()
            with self.assertRaisesRegex(ValueError, "open_scene"):
                open_output(PipelineOutput(SceneFormat.ADAPTER, Path("scene")), root, object())
            with self.assertRaisesRegex(ValueError, "do not open"):
                open_output(PipelineOutput(SceneFormat.PANDA10, Path("candidate.tar.gz")), root)


if __name__ == "__main__":
    unittest.main()
