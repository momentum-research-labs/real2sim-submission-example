"""The RoboSimStudio example with a fake ``ctl`` and a fake RoboSimStudio: the live page, its tools,
the check on the page, the renderer default and the scripted run."""
import importlib
import io
import json
import os
import runpy
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from episodes import arm_episode, shaped_episode, write_robot
from examples_support import FAKE_ROBOSIMSTUDIO, FAKE_RSS_PACKAGE, Replies, call, outputs
from submissions import PipelineInput
from submissions.contract import check_output
from submissions.episode import read_episode
from submissions.harness.scripted import ScriptedStepFailed
from submissions.harness.tools import BUILD_LOG

from robosimstudio_harness.pipeline import RENDERER_ENV, RoboSimStudioPipeline, starter_scene
from robosimstudio_harness.scripted import ScriptedRoboSimStudioPipeline, scripted_scene, scripted_steps
from robosimstudio_harness import live_page
from robosimstudio_harness.tools import MAX_PAGE_RESTARTS, PROBE_ON_PAGE, RoboSimStudioTools

#: A scene.py the check accepts, opened through the fake RoboSimStudio beside it.
PASSING_SCENE = "from stand_in_rss import Sim\nsim = Sim()\nJOINTS = ['shoulder', 'elbow']\n"
PNG = b"\x89PNG\r\n\x1a\nsnapshot"
JPEG = b"\xff\xd8\xffcontact"


class FakeCtl:
    """RoboSimStudio's ``ctl`` without RoboSimStudio: records each command, and for ``snapshot``
    and ``ref frames`` writes the pictures the real one would and prints where. ``reload`` builds
    the file's ``scene`` into ``sim`` as the page does; the commands in ``failing`` fail."""

    def __init__(self, output_dir: Path, failing: tuple[str, ...] = ()):
        self.output_dir, self.failing = output_dir, failing
        self.calls: list[list[str]] = []
        self.namespace: dict | None = None
        self.builds = 0

    def __call__(self, args: list[str], timeout_s: float) -> tuple[int, str]:
        self.calls.append(list(args))
        if args[0] in self.failing:
            return 1, f"Traceback (most recent call last):\n{args[0]}: RTX did not start\n"
        if args[0] == "snapshot":
            snap = self.output_dir / "run" / "snap_001.png"
            snap.parent.mkdir(exist_ok=True)
            snap.write_bytes(PNG)
            (self.output_dir / "elsewhere.png").write_bytes(PNG)
            return 0, f"png: {snap}\nalso: {self.output_dir / 'elsewhere.png'}\n"
        if args[0] == "ref":
            (self.output_dir / "ref" / "contact.jpg").write_bytes(JPEG)
            (self.output_dir / "ref" / "t000.00.jpg").write_bytes(JPEG)
            return 0, "stills: ref/t000.00.jpg\ncontact: ref/contact.jpg (24 tiles, every 0.1 s)\n"
        if args[0] == "reload":
            return self._reload()
        if args[0] == "eval":
            return self._eval(" ".join(args[1:]))
        return 0, f"{args[0]}: ok\n"

    def _reload(self) -> tuple[int, str]:
        folder = str(self.output_dir)
        sys.path.insert(0, folder)
        importlib.invalidate_caches()
        try:
            namespace = runpy.run_path(str(self.output_dir / "scene.py"), run_name="scene")
            if "sim" not in namespace:
                namespace["sim"] = namespace["scene"].build(control_mode="joint_position")
        except Exception:  # noqa: BLE001 — the page prints the traceback
            self.namespace = None
            return 1, "error: " + traceback.format_exc()
        finally:
            sys.path.remove(folder)
        self.namespace = namespace
        self.builds += 1
        return 0, "seconds: 0.1\n"

    def _eval(self, code: str) -> tuple[int, str]:
        """Run ``code`` in the scene's namespace with the page's ``sim``, as ``ctl eval`` does."""
        namespace = self.namespace if self.namespace is not None else {"sim": None}
        out = io.StringIO()
        with redirect_stdout(out):
            exec(compile(code, "<eval>", "exec"), namespace)
        return 0, "stdout: \n " + out.getvalue().replace("\n", "\n ")


class OnThePage(RoboSimStudioPipeline):
    """The pipeline with its model replaced by ``replies``, a fake ``ctl``, and no frames to read."""

    frames_per_camera = 0
    failing: tuple[str, ...] = ()

    def __init__(self, replies: Replies | None = None):
        self.replies, self.lines, self.ctl = replies, [], None

    def model(self, inputs, episode):
        return self.replies

    def progress(self, line):
        self.lines.append(line)

    def run_ctl(self, args, output_dir, timeout_s):
        if self.ctl is None:
            self.ctl = FakeCtl(Path(output_dir), self.failing)
        return self.ctl(args, timeout_s)


class ScriptedOnThePage(ScriptedRoboSimStudioPipeline, OnThePage):
    """The scripted pipeline on the fake page: its own model, the fake ``ctl``."""

    def model(self, inputs, episode):
        return ScriptedRoboSimStudioPipeline.model(self, inputs, episode)


def with_stand_in_rss(test: unittest.TestCase) -> None:
    module = types.ModuleType("robosimstudio")
    exec(compile(FAKE_RSS_PACKAGE, "robosimstudio", "exec"), module.__dict__)
    test.enterContext(mock.patch.dict(sys.modules, {"robosimstudio": module}))


def forget_stand_in(test: unittest.TestCase) -> None:
    """Each test writes its own ``stand_in_rss.py``; drop the one the last test imported."""
    test.addCleanup(sys.modules.pop, "stand_in_rss", None)


class RoboSimStudioTest(unittest.TestCase):
    def setUp(self):
        forget_stand_in(self)
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.inputs = PipelineInput(episode=arm_episode(self.tmp / "episode"),
                                    robot_urdf=write_robot(self.tmp / "robot"))
        self.out = self.tmp / "out"
        self.out.mkdir()
        self.enterContext(mock.patch.dict("os.environ"))

    def test_the_model_works_on_the_live_page_and_finishes_once_the_scene_passes(self):
        replies = Replies(
            [call("ctl", "1", args=["snapshot", "--camera", "top"]),
             call("write_file", "2", path="ref/top.mp4", text="x"),
             call("finish", "3")],                       # the starter needs RoboSimStudio: refused
            [call("write_file", "4", path="stand_in_rss.py", text=FAKE_ROBOSIMSTUDIO),
             call("write_file", "5", path="scene.py", text=PASSING_SCENE),
             call("finish", "6")])
        pipeline = OnThePage(replies)

        result = pipeline.build(self.inputs, self.out)

        self.assertEqual((str(result.entrypoint), result.format.value), ("scene.py", "robosimstudio"))
        self.assertTrue((self.out / "robot" / "robot.urdf").is_file())
        self.assertEqual((self.out / "ref" / "top.mp4").read_bytes(), b"video")
        prompt = "\n".join(part["text"] for part in replies.payload["input"][0]["content"]
                           if part["type"] == "input_text")
        self.assertIn("JOINTS = ['shoulder', 'elbow']", prompt)
        self.assertIn('rss.robot("yam_i2rt")', prompt)
        self.assertIn("Recorded videos:\nref/top.mp4", prompt)
        self.assertIn("=== examples/live/REFERENCE.md ===", replies.payload["instructions"])
        # Each check rebuilds the page's scene and probes it there, then resets the page; a scene
        # that does not build stops at the reload. No second copy of the scene is built here.
        self.assertEqual(pipeline.ctl.calls, [["up", "--scene", str(self.out / "scene.py"), "--hold"],
                                              ["snapshot", "--camera", "top"],
                                              ["reload"],
                                              ["reload"], ["eval", PROBE_ON_PAGE], ["reset"],
                                              ["quit"]])
        results = outputs(replies.payload)
        self.assertIn("read-only", results["2"]["error"])
        self.assertIn("the scene did not open", results["3"]["error"])
        self.assertTrue(results["6"]["ok"])
        images = [part["image_url"] for item in replies.payload["input"] if item.get("role") == "user"
                  for part in item["content"] if part["type"] == "input_image"]
        self.assertEqual(images, ["data:image/png;base64,iVBORw0KGgpzbmFwc2hvdA=="])
        self.assertEqual(json.loads((self.out / BUILD_LOG).read_text())["finished"], "the model called finish")

    def test_the_page_is_stopped_when_the_loop_fails(self):
        class Unreachable:
            name = "unreachable"

            def respond(self, payload):
                raise ConnectionError("the model is unreachable")

        pipeline = OnThePage(Unreachable())
        with self.assertRaises(ConnectionError):
            pipeline.build(self.inputs, self.out)
        self.assertEqual([c[0] for c in pipeline.ctl.calls], ["up", "quit"])

    def test_ctl_runs_only_the_listed_commands_and_returns_the_pictures_they_wrote(self):
        (self.out / "ref").mkdir()
        ctl = FakeCtl(self.out)
        tools = RoboSimStudioTools(self.out, read_episode(self.inputs.episode), ctl)
        for args in (["up"], ["quit"], ["show", "run/snap_001.png"], [], ["--json", "status"],
                     ["status", "--sock", "/tmp/other.sock"], ["log", "--run-dir=/tmp/other"]):
            result, images = tools.call("ctl", {"args": args})
            self.assertTrue("error" in result and not images, args)
        self.assertEqual(ctl.calls, [])
        result, images = tools.call("ctl", {"args": ["snapshot"]})
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(images, [("run/snap_001.png", PNG)])     # not elsewhere.png, outside run/
        _, images = tools.call("ctl", {"args": ["ref", "frames", "ref/top.mp4"]})
        self.assertEqual(images, [("ref/contact.jpg", JPEG)])     # the contact sheet, not each still

    def test_the_check_on_the_page_reports_a_scene_that_breaks_the_contract(self):
        (self.out / "ref").mkdir()
        (self.out / "stand_in_rss.py").write_text(FAKE_ROBOSIMSTUDIO)
        (self.out / "scene.py").write_text(PASSING_SCENE.replace("['shoulder', 'elbow']", "['elbow', 'shoulder']"))
        ctl = FakeCtl(self.out)
        tools = RoboSimStudioTools(self.out, read_episode(self.inputs.episode), ctl)
        result, _ = tools.call("check_scene", {})
        self.assertIn("must start with ['shoulder', 'elbow']", result["error"])
        self.assertEqual(ctl.calls, [["reload"], ["eval", PROBE_ON_PAGE], ["reset"]])
        self.assertEqual(ctl.builds, 1)                            # the page's build, and no other

    def test_the_page_is_reset_even_when_the_check_cannot_run_there(self):
        (self.out / "ref").mkdir()
        (self.out / "scene.py").write_text("sim = object()\n")

        class Silent(FakeCtl):
            def _eval(self, code):
                return 1, "ctl: no reply within 300 s\n"

        ctl = Silent(self.out)
        result, _ = RoboSimStudioTools(self.out, read_episode(self.inputs.episode), ctl).call("check_scene", {})
        self.assertEqual(result["error"], "the check could not run on the live page: ctl: no reply within 300 s")
        self.assertEqual(ctl.calls[-1], ["reset"])

    def test_a_scripted_run_calls_every_tool_on_the_page_then_keeps_the_scene_the_check_passes(self):
        with_stand_in_rss(self)
        pipeline = ScriptedOnThePage()

        result = pipeline.build(self.inputs, self.out)

        self.assertEqual(str(result.entrypoint), "scene.py")
        self.assertEqual([c[0] for c in pipeline.ctl.calls], [
            "up", "status", "reload", "ref", "snapshot", "eval",
            "reload", "eval", "reset",           # check_scene
            "reload", "eval", "reset",           # the loop's own final check
            "quit"])
        self.assertEqual(pipeline.ctl.calls[4], ["snapshot", "--camera", "top"])
        log = json.loads((self.out / BUILD_LOG).read_text())
        self.assertEqual(log["model"], "scripted tool run")
        self.assertTrue(pipeline.lines[0].startswith("scripted tool run: "))
        self.assertEqual([c["tool"] for turn in log["turns"] for c in turn["calls"]], [
            "list_files", "read_file", "ctl", "write_file", "ctl", "ctl", "ctl", "ctl", "check_scene"])
        self.assertEqual(log["checked"]["joints"], ["shoulder", "elbow"])
        self.assertIn("kept the scene", log["finished"])
        self.assertEqual(log["tokens"], 0)

    def test_a_scripted_run_stops_at_the_first_tool_that_fails_and_names_it(self):
        with_stand_in_rss(self)
        pipeline = ScriptedOnThePage()
        pipeline.failing = ("snapshot",)
        with self.assertRaisesRegex(ScriptedStepFailed, r"(?s)step 7 of 9 \(ctl snapshot --camera top\) failed "
                                                        r"with exit code 1: .*RTX did not start"):
            pipeline.build(self.inputs, self.out)
        self.assertEqual([c[0] for c in pipeline.ctl.calls], ["up", "status", "reload", "ref", "snapshot", "quit"])
        self.assertEqual(len(json.loads((self.out / BUILD_LOG).read_text())["turns"]), 7)

    def test_a_scripted_run_stops_when_the_page_did_not_start(self):
        pipeline = ScriptedOnThePage()
        pipeline.failing = ("up",)
        with self.assertRaisesRegex(ScriptedStepFailed, "the live page did not start: ctl up exited 1"):
            pipeline.build(self.inputs, self.out)
        self.assertEqual([c[0] for c in pipeline.ctl.calls], ["up", "quit"])


#: What RoboSimStudio's page printed once its process hit a GPU fault (job-18fd9c21158e).
GPU_FAULT = ("error: RuntimeError: Failed to synchronize event on device cuda:0: Warp CUDA error 700: "
             "an illegal memory access was encountered\n")
NO_PAGE = "ctl: no server at run/ctl.sock\nstart one with: python -m robosimstudio_real2sim_agent up\n"


class BreaksOnce(FakeCtl):
    """A page whose process breaks at the first ``snapshot``, and works again once restarted."""

    def __call__(self, args, timeout_s):
        if args[0] == "snapshot" and not any(c[0] == "snapshot" for c in self.calls):
            self.calls.append(list(args))
            return 1, GPU_FAULT
        return super().__call__(args, timeout_s)


class PageRestartTest(unittest.TestCase):
    def setUp(self):
        forget_stand_in(self)
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.inputs = PipelineInput(episode=arm_episode(self.tmp / "episode"),
                                    robot_urdf=write_robot(self.tmp / "robot"))
        self.out = self.tmp / "out"
        self.out.mkdir()
        (self.out / "ref").mkdir()
        self.restarts: list[str] = []

    def tools(self, ctl):
        def restart():
            self.restarts.append("restart")
            return 0, "page: http://localhost:8080\n"
        return RoboSimStudioTools(self.out, read_episode(self.inputs.episode), ctl, restart)

    def test_a_gpu_fault_restarts_the_page_and_tells_the_model_about_the_contact_buffers(self):
        tools = self.tools(lambda args, timeout_s: (1, GPU_FAULT))
        result, _ = tools.call("ctl", {"args": ["snapshot"]})
        self.assertEqual(self.restarts, ["restart"])
        self.assertIn("restarted (restart 1 of 3): ctl up exited 0. Your files are unchanged", result["page"])
        self.assertIn("nconmax=4096, njmax=4096", result["page"])

    def test_a_page_that_has_gone_is_restarted_from_the_check_without_the_buffer_advice(self):
        tools = self.tools(lambda args, timeout_s: (2, NO_PAGE))
        result, _ = tools.call("check_scene", {})
        self.assertEqual(self.restarts, ["restart"])
        self.assertTrue(result["error"].startswith("the scene did not open: ctl: no server at"))
        self.assertIn("restart 1 of 3", result["error"])
        self.assertNotIn("nconmax", result["error"])

    def test_a_fault_in_the_check_restarts_the_page_after_the_reset(self):
        calls = []

        def ctl(args, timeout_s):
            calls.append(args[0])
            return (0, "seconds: 0.1\n") if args[0] == "reload" else (1, GPU_FAULT)

        tools = self.tools(ctl)
        tools.restart_page = lambda: (calls.append("restart"), (0, ""))[1]
        result, _ = tools.call("check_scene", {})
        self.assertEqual(calls, ["reload", "eval", "reset", "restart"])
        self.assertIn("the check could not run on the live page", result["error"])
        self.assertIn("nconmax", result["error"])

    def test_the_page_is_restarted_at_most_three_times_in_a_build(self):
        tools = self.tools(lambda args, timeout_s: (1, GPU_FAULT))
        pages = [tools.call("ctl", {"args": ["status"]})[0]["page"] for _ in range(MAX_PAGE_RESTARTS + 2)]
        self.assertEqual(len(self.restarts), MAX_PAGE_RESTARTS)
        self.assertIn("restart 3 of 3", pages[2])
        self.assertIn("is not restarted again", pages[3])
        self.assertEqual(pages[3], pages[4])

    def test_output_that_only_mentions_a_cuda_error_does_not_restart_the_page(self):
        source = "raise RuntimeError('Warp CUDA error 700: an illegal memory access')\n"
        failing = "Traceback (most recent call last):\nNameError: name 'rss' is not defined\n"
        tools = self.tools(lambda args, timeout_s: (0, source) if args[0] == "eval" else (1, failing))
        for args in (["eval", "print(source)"], ["status"]):
            result, _ = tools.call("ctl", {"args": args})
            self.assertNotIn("page", result, args)
        self.assertEqual(self.restarts, [])

    def test_the_pipeline_restarts_a_broken_page_and_the_build_goes_on(self):
        class BreaksOnThePage(OnThePage):
            def run_ctl(self, args, output_dir, timeout_s):
                if self.ctl is None:
                    self.ctl = BreaksOnce(Path(output_dir))
                return self.ctl(args, timeout_s)

        self.enterContext(mock.patch.dict("os.environ"))
        replies = Replies([call("ctl", "1", args=["snapshot", "--camera", "top"])],
                          [call("write_file", "2", path="stand_in_rss.py", text=FAKE_ROBOSIMSTUDIO),
                           call("write_file", "3", path="scene.py", text=PASSING_SCENE),
                           call("finish", "4")])
        (self.out / "ref").rmdir()
        pipeline = BreaksOnThePage(replies)

        pipeline.build(self.inputs, self.out)

        up = ["up", "--scene", str(self.out / "scene.py"), "--hold"]
        self.assertEqual(pipeline.ctl.calls, [up, ["snapshot", "--camera", "top"], ["quit"], up,
                                              ["reload"], ["eval", PROBE_ON_PAGE], ["reset"], ["quit"]])
        self.assertIn("live page: restarted, ctl up exited 0", pipeline.lines)
        results = outputs(replies.payload)
        self.assertIn("restart 1 of 3", results["1"]["page"])
        self.assertTrue(results["4"]["ok"])
        self.assertIn("the harness restarts it, up to\n  3 times", replies.payload["instructions"])


class StopTest(unittest.TestCase):
    """``live_page.stop`` on a page that does not answer ``quit``: its process group is stopped."""

    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.out / "run").mkdir()
        self.lines: list[str] = []

    def server(self, code: str) -> subprocess.Popen:
        proc = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        (self.out / "run" / "serve.pid").write_text(str(proc.pid))
        time.sleep(0.3)  # let it install its handlers
        return proc

    def unanswered(self, args, timeout_s):
        return None, "ctl quit did not finish"

    def test_a_server_that_does_not_answer_quit_is_stopped_and_waited_for(self):
        proc = self.server("import time; time.sleep(60)")
        live_page.stop(self.unanswered, self.out, self.lines.append)
        self.assertEqual(proc.wait(timeout=5), -signal.SIGTERM)

    def test_a_server_that_ignores_sigterm_is_killed(self):
        proc = self.server("import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)")
        with mock.patch.object(live_page, "STOP_WAIT_S", 0.5):
            live_page.stop(self.unanswered, self.out, self.lines.append)
        self.assertEqual(proc.wait(timeout=5), -signal.SIGKILL)

    def test_a_page_that_quits_is_not_signalled(self):
        with mock.patch.object(os, "killpg") as killpg:
            live_page.stop(lambda args, timeout_s: (0, ""), self.out, self.lines.append)
        killpg.assert_not_called()
        self.assertEqual(self.lines, ["live page: ctl quit exited 0"])


#: A passing scene.py whose ``sim.render``, where RoboSimStudio chooses its renderer, writes down the
#: renderer the process's environment names.
RECORDING_SCENE = f"""import os
from pathlib import Path
from stand_in_rss import Sim

class RecordingSim(Sim):
    def render(self, camera=None):
        Path(__file__).with_name("renderer.txt").write_text(os.environ.get({RENDERER_ENV!r}, "unset"))
        return super().render(camera)

sim = RecordingSim()
JOINTS = ['shoulder', 'elbow']
"""


class RendererTest(unittest.TestCase):
    def setUp(self):
        forget_stand_in(self)

    def test_the_page_its_ctl_commands_and_the_final_check_render_with_the_build_renderer(self):
        for job_renderer, expected in [(None, "tiled"), ("rtx", "rtx")]:
            sys.modules.pop("stand_in_rss", None)
            with self.subTest(job=job_renderer), tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.dict("os.environ", clear=False):
                tmp = Path(tmp)
                inputs = PipelineInput(episode=arm_episode(tmp / "episode"), robot_urdf=write_robot(tmp / "robot"))
                out = tmp / "out"
                out.mkdir()
                import os
                os.environ.pop(RENDERER_ENV, None)
                if job_renderer:
                    os.environ[RENDERER_ENV] = job_renderer
                ctl, seen = FakeCtl(out), []

                def ctl_process(argv, *, env, timeout, **_):
                    """The harness's own run_ctl starts this in place of RoboSimStudio's ctl."""
                    args = argv[argv.index("--run-dir") + 2:]
                    seen.append((args[0], env.get(RENDERER_ENV)))
                    code, text = ctl(args, timeout)
                    return subprocess.CompletedProcess(argv, code, text, "")

                replies = Replies([call("write_file", "1", path="stand_in_rss.py", text=FAKE_ROBOSIMSTUDIO),
                                   call("write_file", "2", path="scene.py", text=RECORDING_SCENE),
                                   call("ctl", "3", args=["status"]),
                                   call("finish", "4")])

                class ThroughCtl(RoboSimStudioPipeline):
                    frames_per_camera = 0

                    def model(self, inputs, episode):
                        return replies

                    def progress(self, line):
                        pass

                with mock.patch.object(subprocess, "run", ctl_process):
                    result = ThroughCtl().build(inputs, out)
                self.assertEqual([command for command, _ in seen], ["up", "status", "reload", "eval", "reset", "quit"])
                self.assertEqual({renderer for _, renderer in seen}, {expected})
                # The job's final check opens scene.py again in the build's process, after build returns.
                (out / "renderer.txt").unlink()
                check_output(result, out, joint_names=["shoulder", "elbow"])
                self.assertEqual((out / "renderer.txt").read_text(), expected)


#: Two differently shaped episodes, like the Feather recordings: limbs of 7, 2 and 1 joints with two
#: cameras, and both arms with a torso and neck (17 joints) with one camera.
SHAPES = [({"left_arm": 7, "neck": 2, "torso": 1}, ["head", "wrist"]),
          ({"left_arm": 7, "torso": 1, "neck": 2, "right_arm": 7}, ["head"])]


class EpisodeShapeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with_stand_in_rss(self)

    def episodes(self):
        for limbs, cameras in SHAPES:
            directory = shaped_episode(self.tmp / "-".join(limbs), limbs, cameras)
            yield limbs, cameras, read_episode(directory)

    def test_the_scripted_scene_has_one_arm_with_every_joint_in_episode_order(self):
        for limbs, cameras, episode in self.episodes():
            with self.subTest(joints=len(episode.joint_names)):
                namespace = runpy.run_path(self.write(scripted_scene("robot.urdf", episode)))
                arms = namespace["scene"].arms()
                self.assertEqual(len(arms), 1)
                self.assertEqual(list(arms[0]["joint_names"]), episode.joint_names)
                self.assertEqual(len(episode.joint_names), sum(limbs.values()))
                self.assertEqual(namespace["JOINTS"], episode.joint_names)
                self.assertEqual([spec["name"] for spec in namespace["scene"].added[1:]], sorted(cameras))
                # The job's check builds it with joint_position control, which needs arms of one width.
                namespace["scene"].build(control_mode="joint_position")

    def test_one_arm_per_limb_is_what_the_check_could_not_drive(self):
        # The scene of job-a348bb55e60e, for this fake RoboSimStudio: arms of 7, 2 and 1 joints.
        limbs, _, episode = next(self.episodes())
        arms = ", ".join(f"rss.ArmSpec(name={limb!r}, joint_names={tuple(k for k in episode.joint_names if k.startswith(limb))!r})"
                         for limb in limbs)
        namespace = runpy.run_path(self.write(
            f"import robosimstudio as rss\nscene = rss.Scene()\nscene.add(rss.robot(arms=[{arms}]))\n"))
        with self.assertRaisesRegex(ValueError, "'joint_position' is not among the modes"):
            namespace["scene"].build(control_mode="joint_position")

    def test_the_starter_scene_and_scripted_steps_follow_the_episode(self):
        for _, cameras, episode in self.episodes():
            with self.subTest(joints=len(episode.joint_names)):
                self.assertIn(f"JOINTS = {episode.joint_names!r}", starter_scene(episode.joint_names))
                steps = scripted_steps("robot.urdf", episode)
                ctl = [step.arguments["args"] for step in steps if step.tool == "ctl"]
                first = min(cameras)
                self.assertIn(["ref", "frames", f"ref/{first}.mp4"], ctl)
                self.assertIn(["snapshot", "--camera", first], ctl)

    def test_the_pipeline_copies_each_recorded_camera_and_starts_with_the_episode_joints(self):
        robot = write_robot(self.tmp / "robot")
        for limbs, cameras, episode in self.episodes():
            with self.subTest(joints=len(episode.joint_names)):
                out = self.tmp / f"out-{len(episode.joint_names)}"
                out.mkdir()
                pipeline = OnThePage(Replies([call("list_files", "1")]))
                pipeline.limits = pipeline.limits.__class__(turns=1)
                with self.assertRaises(RuntimeError):
                    pipeline.build(PipelineInput(episode.path, robot), out)
                self.assertEqual(sorted(p.name for p in (out / "ref").iterdir()), [f"{c}.mp4" for c in sorted(cameras)])
                self.assertIn(f"JOINTS = {episode.joint_names!r}", (out / "scene.py").read_text())

    def write(self, text: str) -> str:
        path = self.tmp / f"scene_{len(list(self.tmp.glob('scene_*.py')))}.py"
        path.write_text(text)
        return str(path)


if __name__ == "__main__":
    unittest.main()
