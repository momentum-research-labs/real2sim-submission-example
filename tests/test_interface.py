"""Build, move, and drive a tiny MuJoCo scene with recorded and feedback controls."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

import mujoco

from submissions import PipelineInput, PipelineOutput, Real2SimPipeline, SceneFormat


class TestSliderPipeline(Real2SimPipeline):
    """One-joint synthetic fixture for checking the return contract."""

    def build(self, inputs: PipelineInput, output_dir: Path) -> PipelineOutput:
        episode = json.loads((inputs.episode / "episode.json").read_text())
        joint, = (joint["id"] for joint in episode["embodiment"]["joints"])
        axis = "1 0 0"
        if inputs.robot_urdf:
            robot_joint = ET.parse(inputs.robot_urdf).find("joint")
            if robot_joint is None or robot_joint.get("name") != joint:
                raise ValueError("the test robot joint must match the recording")
            axis = robot_joint.find("axis").attrib["xyz"]
        scene = ET.fromstring("""
            <mujoco>
              <option timestep="0.004166666666666667" gravity="0 0 0"/>
              <worldbody>
                <camera name="exterior" pos="0 -1 1"/>
                <body name="slider"><joint type="slide"/><geom type="sphere" size=".02" mass=".05"/></body>
              </worldbody>
              <actuator><position kp="10" kv="2"/></actuator>
            </mujoco>""")
        scene.find(".//joint").attrib.update(name=joint, axis=axis)
        scene.find(".//position").attrib.update(name=joint, joint=joint)
        entry = Path("scene.xml")
        ET.ElementTree(scene).write(output_dir / entry, encoding="utf-8")
        return PipelineOutput(SceneFormat.MJCF, entry)


class InterfaceTest(unittest.TestCase):
    def test_relocated_scene_runs_both_control_modes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            episode = root / "episode"
            episode.mkdir()
            (episode / "episode.json").write_text(json.dumps({
                "format": "momentum-real2sim-episode-v1", "instruction": None, "outcome": None,
                "embodiment": {"id": "cart", "name": "Cart",
                               "joints": [{"limb": "base", "id": "rail", "unit": "m"}],
                               "cameras": [{"name": "exterior", "mount": "base"}]},
                "telemetry": None, "cameras": {}}))
            robot = root / "robot.urdf"
            robot.write_text('<robot name="cart"><joint name="rail" type="prismatic"><axis xyz="0 1 0"/></joint></robot>')
            output = root / "output"
            output.mkdir()
            result = TestSliderPipeline().build(PipelineInput(episode, robot), output)
            entry = result.resolve(output.rename(root / "relocated"))
            model = mujoco.MjModel.from_xml_path(str(entry))
            self.assertEqual(model.joint("rail").axis.tolist(), [0, 1, 0])
            recorded = [0.10] * 30 + [0.20] * 30
            for feedback in (False, True):
                data = mujoco.MjData(model)
                commands = []
                for target in recorded:
                    command = min(0.25, float(data.qpos[0]) + 0.04) if feedback else target
                    commands.append(command)
                    data.ctrl[0] = command
                    mujoco.mj_step(model, data, nstep=4)
                self.assertAlmostEqual(data.time, 1.0)
                self.assertGreater(float(data.qpos[0]), 0.02)
                if feedback:
                    self.assertGreater(len(set(commands)), 2)

    def test_missing_and_escaping_entrypoints_are_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "out"
            artifact.mkdir()
            with self.assertRaises(ValueError):
                PipelineOutput(SceneFormat.MJCF, Path("../other.xml"))
            with self.assertRaises(ValueError):
                PipelineOutput(SceneFormat.MJCF, Path("missing.xml")).resolve(artifact)
            (root / "other.xml").touch()
            (artifact / "scene.xml").symlink_to(root / "other.xml")
            with self.assertRaises(ValueError):
                PipelineOutput(SceneFormat.MJCF, Path("scene.xml")).resolve(artifact)
