"""The minimal MuJoCo example: its pipeline through the model loop, its tools, its replay video."""
import json
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from episodes import URDF, arm_episode, scene_xml, shaped_episode, write_episode, write_robot
from examples_support import Replies, call, outputs
from submissions import PipelineInput
from submissions.contract import check_output
from submissions.episode import read_episode
from submissions.harness.loop import Limits
from submissions.harness.tools import BUILD_LOG

from minimal_mujoco.pipeline import MinimalMujocoPipeline
from minimal_mujoco.tools import MujocoTools

JOINTS = [{"limb": "arm", "id": "shoulder", "unit": "rad"}, {"limb": "arm", "id": "elbow", "unit": "rad"}]
RATE_HZ = 20.0


def arm_scene(kp: float = 200, elbow_range: str = "-2 2") -> str:
    """Two hinges driven by position actuators, no gravity, so tracking depends only on the gains."""
    return f"""<mujoco><compiler angle="radian"/><option gravity="0 0 0" timestep="0.002"/>
      <worldbody><light pos="0 0 3"/><geom type="plane" size="1 1 0.1" rgba=".8 .8 .8 1"/>
        <camera name="top" pos="0 -1.2 1.2" xyaxes="1 0 0 0 0.7 0.7"/>
        <body name="upper" pos="0 0 .5"><joint name="shoulder" type="hinge" axis="0 0 1" damping="2"/>
          <geom type="capsule" fromto="0 0 0 .3 0 0" size=".03" mass="1"/>
          <body name="lower" pos=".3 0 0"><joint name="elbow" type="hinge" axis="0 1 0" range="{elbow_range}"
              limited="true" damping="2"/>
            <geom type="capsule" fromto="0 0 0 .25 0 0" size=".025" mass=".5"/></body></body>
      </worldbody>
      <actuator><position name="shoulder" joint="shoulder" kp="{kp}"/>
        <position name="elbow" joint="elbow" kp="{kp}"/></actuator></mujoco>"""


def swinging_episode(directory: Path, video: Path | None = None) -> Path:
    times = np.arange(60) / RATE_HZ
    measured = np.stack([0.8 * np.sin(times), 0.5 * np.sin(2 * times)], axis=1)
    return write_episode(directory, joints=JOINTS, rate_hz=RATE_HZ,
                         channels=[{"role": "measured", "limb": "arm", "keys": ["shoulder", "elbow"],
                                    "units": ["rad", "rad"], "values": measured}],
                         cameras={} if video is None else {"top": video.read_bytes()})


def can_render() -> bool:
    try:
        import mujoco

        with mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco/>"), 16, 16):
            return True
    except Exception:
        return False


needs_rendering = unittest.skipUnless(can_render(), "no OpenGL for MuJoCo here")
needs_ffmpeg = unittest.skipUnless(shutil.which("ffmpeg"), "no ffmpeg here")


def test_video(path: Path) -> Path:
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=3:size=320x240:rate=20",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


class Answered(MinimalMujocoPipeline):
    """The pipeline with its model replaced by ``replies``, and no frames to read."""

    frames_per_camera = 0

    def __init__(self, replies: Replies):
        self.replies, self.lines = replies, []

    def model(self):
        return self.replies

    def progress(self, line):
        self.lines.append(line)


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.inputs = PipelineInput(episode=arm_episode(self.tmp / "episode"),
                                    robot_urdf=write_robot(self.tmp / "robot"))
        self.out = self.tmp / "out"
        self.out.mkdir()

    def test_the_model_fixes_what_check_scene_reports_and_finishes(self):
        replies = Replies(
            [call("write_file", "1", path="scene.xml", text=scene_xml(actuators="")), call("check_scene", "2")],
            [{"type": "message", "role": "assistant", "content": []}],
            [call("write_file", "3", path="scene.xml", text=scene_xml()), call("finish", "4")])
        result = Answered(replies).build(self.inputs, self.out)

        prompt = [part["text"] for part in replies.payload["input"][0]["content"] if part["type"] == "input_text"]
        self.assertIn(URDF, prompt[0])
        self.assertEqual(prompt[1].splitlines()[1:], ["meshes/part.stl", "robot.urdf"])
        self.assertTrue({tool["name"] for tool in replies.payload["tools"]} >= {"render", "compare", "finish"})
        results = outputs(replies.payload)
        self.assertIn("joints must start with ['shoulder', 'elbow']", results["2"]["error"])
        self.assertTrue(results["4"]["ok"])
        log = json.loads((self.out / BUILD_LOG).read_text())
        self.assertEqual((log["harness"], log["finished"], log["tokens"]),
                         ("Answered", "the model called finish", 30))
        moved = shutil.move(self.out, self.tmp / "moved")
        self.assertEqual(check_output(result, Path(moved), joint_names=["shoulder", "elbow"])["cameras"], ["top"])

    def test_at_the_turn_limit_a_scene_that_fails_the_check_fails_the_build(self):
        pipeline = Answered(Replies([call("list_files", "1")]))
        pipeline.limits = Limits(turns=2)
        with self.assertRaisesRegex(RuntimeError, r"stopped at the turn limit \(2\) without a valid scene"):
            pipeline.build(self.inputs, self.out)

    def test_joints_and_cameras_come_from_the_episode(self):
        for limbs, cameras in [({"left_arm": 7, "neck": 2, "torso": 1}, ["head", "wrist"]),
                               ({"left_arm": 7, "torso": 1, "neck": 2, "right_arm": 7}, ["head"])]:
            with self.subTest(joints=sum(limbs.values()), cameras=len(cameras)):
                name = "-".join(limbs)
                episode = shaped_episode(self.tmp / f"episode-{name}", limbs, cameras)
                out = self.tmp / f"out-{name}"
                out.mkdir()
                replies = Replies([call("list_files", "1")])
                pipeline = Answered(replies)
                pipeline.limits = Limits(turns=1)
                with self.assertRaises(RuntimeError):
                    pipeline.build(PipelineInput(episode, self.inputs.robot_urdf), out)
                joints = read_episode(episode).joint_names
                self.assertEqual(len(joints), sum(limbs.values()))
                sent = json.loads(replies.payload["input"][0]["content"][2]["text"].split("\n", 1)[1])
                self.assertEqual(sent["joints_in_order"], joints)
                self.assertEqual(sorted(sent["cameras"]), sorted(cameras))
                self.assertEqual(pipeline.lines[0], f"replies: building a scene for {len(joints)} joints "
                                                    f"and {len(cameras)} cameras; log in {out / BUILD_LOG}")


class ToolsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.tmp / "out"
        (self.out / "robot").mkdir(parents=True)

    def tools(self, video: Path | None = None) -> MujocoTools:
        return MujocoTools(self.out, read_episode(swinging_episode(self.tmp / "episode", video)))

    def test_tracking_error_shows_weak_gains_and_a_joint_range_too_narrow(self):
        tools = self.tools()

        def tracking(scene: str) -> dict:
            (self.out / "scene.xml").write_text(scene)
            return tools.replay(tools.load())["tracking"]

        good = tracking(arm_scene())
        self.assertTrue(all(joint["rms"] < 0.05 for joint in good.values()), good)
        weak = tracking(arm_scene(kp=0.5))
        self.assertGreater(weak["shoulder"]["rms"], 5 * good["shoulder"]["rms"])
        narrow = tracking(arm_scene(elbow_range="-0.1 0.1"))
        # MuJoCo's joint limits are soft, so a strong actuator presses a little past them.
        self.assertGreater(narrow["elbow"]["max"], 10 * good["elbow"]["max"])
        self.assertAlmostEqual(narrow["shoulder"]["rms"], good["shoulder"]["rms"], delta=1e-3)

    def test_a_scene_missing_a_recorded_joint_is_reported_to_the_model(self):
        (self.out / "scene.xml").write_text(arm_scene().replace('name="elbow" type', 'name="knee" type')
                                            .replace('joint="elbow"', 'joint="knee"'))
        self.assertIn("no joint", self.tools().call("compare", {"camera": "top", "times_s": [1.0]})[0]["error"])

    @needs_rendering
    def test_render_shows_the_scene_and_names_the_cameras_when_one_is_wrong(self):
        tools = self.tools()
        (self.out / "scene.xml").write_text(arm_scene())
        result, images = tools.call("render", {"camera": "top", "time_s": 1.0})
        self.assertAlmostEqual(result["time_s"], 1.0)
        self.assertTrue(images[0][1].startswith(b"\x89PNG"))
        self.assertIn("'top'", tools.call("render", {"camera": "side", "time_s": None})[0]["error"])

    @needs_rendering
    @needs_ffmpeg
    def test_compare_pairs_the_recorded_frame_with_the_render(self):
        tools = self.tools(test_video(self.tmp / "top.mp4"))
        (self.out / "scene.xml").write_text(arm_scene())
        result, images = tools.call("compare", {"camera": "top", "times_s": [0.5, 2.0]})
        self.assertEqual(set(result["tracking"]), {"shoulder", "elbow"})
        self.assertEqual(result["against"], "measured")
        self.assertEqual([label for label, _ in images], ["top at 0.50 s: left recorded, right simulated",
                                                          "top at 2.00 s: left recorded, right simulated"])
        # Side by side at the recorded camera's 4:3 aspect: two 640x480 halves.
        self.assertEqual(struct.unpack(">II", images[0][1][16:24]), (1280, 480))

    @needs_rendering
    @needs_ffmpeg
    def test_side_by_side_writes_the_recorded_and_simulated_camera_frame_for_frame(self):
        from minimal_mujoco.side_by_side import side_by_side
        from submissions.harness.video import rgb_frame

        video = test_video(self.tmp / "top.mp4")
        episode = swinging_episode(self.tmp / "episode", video)
        (self.out / "scene.xml").write_text(arm_scene())

        summary = side_by_side(self.out, episode, self.tmp / "pair.mp4", camera="top", fps=10)

        # 60 samples at 20 Hz end at 2.95 s: frames at 0.0, 0.1, … 2.9 s.
        self.assertEqual((summary["frames"], summary["size"]), (30, [1280, 480]))
        self.assertEqual((summary["against"], summary["unstable_at_s"]), ("measured", None))
        first = rgb_frame(self.tmp / "pair.mp4", 0.0, 1280, 480).astype(int)
        recorded = rgb_frame(episode / "cameras" / "top.mp4", 0.0, 640, 480).astype(int)
        self.assertLess(np.abs(first[:, :640] - recorded).mean(), 12)     # the left half is the recording
        self.assertGreater(np.abs(first[:, 640:] - recorded).mean(), 40)  # the right half is the scene
        with self.assertRaisesRegex(ValueError, r"the episode has no 'side' video; it has \['top'\]"):
            side_by_side(self.out, episode, self.tmp / "none.mp4", camera="side")


if __name__ == "__main__":
    unittest.main()
