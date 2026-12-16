"""The structural check: what a scene must do to pass, for MJCF and adapter scenes."""
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from episodes import scene_xml, write_robot
from submissions import Action, Observation, PipelineOutput, SceneFormat
from submissions.contract import ContractError, check_output

MJCF = PipelineOutput(SceneFormat.MJCF, Path("scene.xml"))
ADAPTER = PipelineOutput(SceneFormat.ADAPTER, Path("scene.json"))


class HeldArm:
    """A ``Simulation`` of a two-joint arm with no physics: it holds whatever it is told to.
    ``broken`` names the one way it breaks the interface."""

    joints = ("shoulder", "elbow")

    def __init__(self, broken: str | None = None):
        self.broken = broken
        self.time_s = 0.0
        self.positions = [0.0, 0.1]

    def observe(self) -> Observation:
        image = np.zeros((4, 6) if self.broken == "grey image" else (4, 6, 3), np.uint8)
        joints = self.positions[:1] if self.broken == "one joint" else self.positions
        return Observation(images={"top": image}, joint_position=joints, gripper_close=0.0)

    def step(self, action: Action, dt_s: float) -> None:
        self.positions = list(action.joint_position)
        self.time_s += 0.0 if self.broken == "frozen clock" else dt_s

    def scoring_state(self) -> dict:
        return {"joints": float("nan") if self.broken == "nan score" else self.positions}


class Adapter:
    """A pipeline whose scene only it opens, as :class:`HeldArm`."""

    def __init__(self, broken: str | None = None):
        self.broken = broken

    @contextmanager
    def open_scene(self, entrypoint: Path):
        if self.broken == "no scene":
            raise FileNotFoundError(entrypoint)
        yield HeldArm(self.broken)


class ContractTest(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        write_robot(self.out / "robot")

    def check(self, scene: str, joints=("shoulder", "elbow")) -> dict:
        (self.out / "scene.xml").write_text(scene)
        return check_output(MJCF, self.out, joint_names=list(joints))

    def test_a_scene_that_opens_steps_and_renders_passes(self):
        checked = self.check(scene_xml())
        self.assertEqual((checked["joints"], checked["cameras"]), (["shoulder", "elbow"], ["top"]))
        self.assertEqual(checked["steps_checked"], 200)
        # Actuators for joints the recording left out may follow the recorded ones.
        self.assertEqual(self.check(scene_xml(), joints=["shoulder"])["joints"], ["shoulder", "elbow"])

    def test_mjcf_scenes_that_break_the_contract_are_refused(self):
        cases = [
            (scene_xml(camera=""), "no named camera"),
            (scene_xml(actuators='<position name="elbow" joint="elbow" kp="10"/>'
                                 '<position name="shoulder" joint="shoulder" kp="10"/>'), "must start with"),
            (scene_xml(actuators='<velocity name="shoulder" joint="shoulder" kv="1"/>'
                                 '<position name="elbow" joint="elbow" kp="10"/>'), "must be a <position> actuator"),
            ("<mujoco><worldbody><geom type='nonsense'/></worldbody></mujoco>", "the scene did not open"),
            ('<mujoco><include file="/etc/hosts"/></mujoco>', "outside the output folder"),
            ('<mujoco><asset><mesh name="m" file="../robot/meshes/part.stl"/></asset></mujoco>',
             "outside the output folder"),
            ('<mujoco><compiler meshdir="C:/meshes"/></mujoco>', "outside the output folder"),
        ]
        for scene, problem in cases:
            with self.subTest(problem=problem), self.assertRaisesRegex(ContractError, problem):
                self.check(scene)

    def test_a_file_named_outside_through_an_include_or_a_link_is_refused(self):
        outside = self.out.parent / f"{self.out.name}-secret.xml"
        outside.write_text("<mujoco/>")
        self.addCleanup(outside.unlink)
        (self.out / "parts.xml").write_text(f'<mujoco><include file="{outside}"/></mujoco>')
        with self.assertRaisesRegex(ContractError, "outside the output folder"):
            self.check('<mujoco><include file="parts.xml"/></mujoco>', joints=[])
        (self.out / "link.xml").symlink_to(outside)
        (self.out / "parts.xml").write_text('<mujoco><include file="link.xml"/></mujoco>')
        with self.assertRaisesRegex(ContractError, "outside the output folder"):
            self.check('<mujoco><include file="parts.xml"/></mujoco>', joints=[])

    def test_adapter_scenes_that_break_the_interface_are_refused(self):
        (self.out / "scene.json").write_text("{}")
        self.assertEqual(check_output(ADAPTER, self.out, joint_names=["shoulder", "elbow"],
                                      pipeline=Adapter())["cameras"], ["top"])
        cases = [(object(), "must define open_scene"),
                 (Adapter("no scene"), "the scene did not open: FileNotFoundError"),
                 (Adapter("grey image"), r"must be \(height, width, 3\) uint8"),
                 (Adapter("one joint"), "1 joint positions for the 2 joints"),
                 (Adapter("frozen clock"), "time_s did not advance"),
                 (Adapter("nan score"), "not JSON without NaN")]
        for pipeline, problem in cases:
            with self.subTest(problem=problem), self.assertRaisesRegex(ContractError, problem):
                check_output(ADAPTER, self.out, joint_names=["shoulder", "elbow"], pipeline=pipeline)


if __name__ == "__main__":
    unittest.main()
