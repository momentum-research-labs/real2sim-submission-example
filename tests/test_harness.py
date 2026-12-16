"""The harness kit without a simulator: the model loop, the file tools, the scripted model, PNGs."""
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

from episodes import arm_episode
from submissions.contract import ContractError
from submissions.episode import read_episode
from submissions.harness.loop import Limits, run_tool_loop
from submissions.harness.scripted import ScriptedModel, ScriptedStepFailed, Step
from submissions.harness.tools import BUILD_LOG, FolderTools
from submissions.harness.video import png, video_duration


class NoteTools(FolderTools):
    """A tool set whose scene is ``scene.txt``, which passes the check when it reads ``good``."""

    read_only = ("robot",)

    def contract_check(self) -> dict:
        scene = self.output_dir / "scene.txt"
        if not scene.is_file() or scene.read_text() != "good":
            raise ContractError("scene.txt must read 'good'")
        return {"joints": self.joint_names}


def call(name: str, call_id: str, **arguments) -> dict:
    return {"type": "function_call", "name": name, "call_id": call_id,
            "arguments": json.dumps(arguments), "status": "completed"}


class Replies:
    """A model that answers with fixed outputs, the last one repeated, 10 tokens each."""

    name = "replies"

    def __init__(self, *turns: list[dict]):
        self.turns, self.payloads = list(turns), []

    def respond(self, payload: dict) -> dict:
        self.payloads.append(payload)
        output = self.turns[min(len(self.payloads), len(self.turns)) - 1]
        return {"status": "completed", "output": output, "usage": {"total_tokens": 10}}


def outputs(payload: dict) -> dict[str, dict]:
    return {item["call_id"]: json.loads(item["output"]) for item in payload["input"]
            if item.get("type") == "function_call_output"}


class LoopTest(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = tmp / "out"
        (self.out / "robot").mkdir(parents=True)
        (self.out / "robot" / "robot.urdf").write_text("<robot/>")
        self.tools = NoteTools(self.out, read_episode(arm_episode(tmp / "episode")))
        self.lines: list[str] = []

    def run_loop(self, model, limits=Limits()):
        run_tool_loop(model, self.tools, instructions="build it", tool_specs=[], prompt=[],
                      limits=limits, harness="Test", progress=self.lines.append)
        return json.loads((self.out / BUILD_LOG).read_text())

    def test_the_model_fixes_what_check_scene_reports_and_finishes(self):
        model = Replies(
            [call("write_file", "1", path="scene.txt", text="bad"), call("check_scene", "2")],
            [{"type": "message", "role": "assistant",
              "content": [{"type": "output_text", "text": "Fixing it."}]}],   # no call: nudged on
            [call("write_file", "3", path="scene.txt", text="good"), call("finish", "4")])
        log = self.run_loop(model)
        results = outputs(model.payloads[-1])
        self.assertIn("must read 'good'", results["2"]["error"])
        self.assertTrue(results["4"]["ok"])
        self.assertEqual([c["tool"] for t in log["turns"] for c in t["calls"]],
                         ["write_file", "check_scene", "write_file", "finish"])
        self.assertEqual((log["finished"], log["tokens"], log["harness"], log["model"]),
                         ("the model called finish", 30, "Test", "replies"))
        self.assertIn("Keep working with the tools", json.dumps(model.payloads[2]["input"]))
        self.assertEqual(self.lines[0], f"replies: building a scene for 2 joints and 1 cameras; "
                                        f"log in {self.out / BUILD_LOG}")
        self.assertEqual(self.lines[1:4], ["turn 1/40 at 0 s: 10 tokens, 10 in all",
                                           '  write_file(path="scene.txt", text="bad") -> {"path": "scene.txt", "bytes": 3}',
                                           "  check_scene() -> {\"error\": \"scene.txt must read 'good'\"}"])
        self.assertEqual(self.lines[-1], "the model called finish after 3 turns and 30 tokens")

    def test_at_the_turn_limit_a_passing_scene_is_kept_and_a_failing_one_fails(self):
        log = self.run_loop(Replies([call("write_file", "1", path="scene.txt", text="good")],
                                    [call("list_files", "2")]), Limits(turns=2))
        self.assertIn("kept the scene", log["finished"])
        self.assertEqual(log["checked"], {"joints": ["shoulder", "elbow"]})
        (self.out / "scene.txt").unlink()
        with self.assertRaisesRegex(RuntimeError, r"stopped at the turn limit \(2\) without a valid scene"):
            self.run_loop(Replies([call("list_files", "1")]), Limits(turns=2))

    def test_the_token_limit_stops_the_loop(self):
        with self.assertRaisesRegex(RuntimeError, "token limit"):
            self.run_loop(Replies([call("list_files", "1")]), Limits(total_tokens=25))
        self.assertEqual(len(json.loads((self.out / BUILD_LOG).read_text())["turns"]), 3)

    def test_images_go_back_as_a_user_message_after_the_result(self):
        class Pictures(NoteTools):
            def run(self, name, arguments):
                if name == "snap":
                    return {"ok": True}, [("a picture", b"\xff\xd8jpeg")]
                return super().run(name, arguments)

        self.tools = Pictures(self.out, self.tools.episode)
        model = Replies([call("snap", "1")], [call("write_file", "2", path="scene.txt", text="good"),
                                              call("finish", "3")])
        self.run_loop(model)
        # The loop sends one growing conversation: the picture follows the call's result.
        items = model.payloads[-1]["input"]
        result = next(i for i, item in enumerate(items) if item.get("call_id") == "1"
                      and item["type"] == "function_call_output")
        picture = items[result + 1]["content"]
        self.assertEqual(picture[0]["text"], "a picture")
        self.assertTrue(picture[1]["image_url"].startswith("data:image/jpeg;base64,"))


class FolderToolsTest(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.tmp, self.out = tmp, tmp / "out"
        (self.out / "robot").mkdir(parents=True)
        (self.out / "robot" / "robot.urdf").write_text("<robot/>")
        self.tools = NoteTools(self.out, read_episode(arm_episode(tmp / "episode")))

    def test_files_outside_the_folder_or_read_only_are_refused(self):
        for path, problem in [("../outside.xml", "not a path inside"), ("/etc/hosts", "not a path inside"),
                              ("C:/scene.xml", "not a path inside"), ("robot/robot.urdf", "read-only"),
                              (BUILD_LOG, "read-only")]:
            with self.subTest(path=path):
                self.assertIn(problem, self.tools.call("write_file", {"path": path, "text": "x"})[0]["error"])

    def test_files_are_written_read_and_listed_and_links_out_are_refused(self):
        self.assertEqual(self.tools.call("write_file", {"path": "parts/a.txt", "text": "abc"})[0]["bytes"], 3)
        self.assertEqual(self.tools.call("read_file", {"path": "parts/a.txt"})[0]["text"], "abc")
        self.assertEqual(self.tools.call("list_files", {})[0]["files"], ["parts/a.txt", "robot/robot.urdf"])
        (self.tmp / "secret").write_text("key")
        (self.out / "link").symlink_to(self.tmp / "secret")
        self.assertIn("outside the output folder", self.tools.call("read_file", {"path": "link"})[0]["error"])
        self.assertIn("no tool", self.tools.call("exec", {"argv": ["sh"]})[0]["error"])
        self.assertIn("bad arguments", self.tools.call("read_file", {})[0]["error"])


class ScriptedModelTest(unittest.TestCase):
    def test_each_step_is_one_call_and_a_failed_step_stops_the_run_by_name(self):
        model = ScriptedModel([Step("ctl", {"args": ["snapshot", "--camera", "top"]}),
                               Step("ctl", {"args": ["eval", "print(42)"]}, expect="42")])
        self.assertEqual(model.turns, 3)
        payload = {"input": []}
        first = model.respond(payload)["output"][0]
        self.assertEqual((first["name"], first["call_id"]), ("ctl", "scripted-1"))
        payload["input"].append({"type": "function_call_output", "call_id": "scripted-1",
                                 "output": json.dumps({"exit_code": 0, "output": "ok"})})
        model.respond(payload)
        payload["input"].append({"type": "function_call_output", "call_id": "scripted-2",
                                 "output": json.dumps({"exit_code": 0, "output": "41"})})
        with self.assertRaisesRegex(ScriptedStepFailed, r"step 2 of 2 \(ctl eval print\(42\)\) failed "
                                                        r"with its output does not contain '42'"):
            model.respond(payload)

    def test_after_the_last_step_it_answers_with_a_message(self):
        model = ScriptedModel([Step("list_files")])
        model.respond({"input": []})
        last = model.respond({"input": [{"type": "function_call_output", "call_id": "scripted-1",
                                         "output": json.dumps({"files": []})}]})
        self.assertEqual(last["output"][0]["type"], "message")


class PictureTest(unittest.TestCase):
    def test_png_holds_the_pixels(self):
        pixels = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
        data = png(pixels)
        self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(struct.unpack(">II", data[16:24]), (3, 2))
        idat = data.index(b"IDAT")
        length = struct.unpack(">I", data[idat - 4:idat])[0]
        self.assertEqual(zlib.decompress(data[idat + 4:idat + 4 + length]),
                         b"".join(b"\0" + row.tobytes() for row in pixels))

    def test_video_duration_is_read_from_what_ffmpeg_prints(self):
        self.assertEqual(video_duration("  Duration: 01:02:03.50, start: 0.000000, bitrate: 1205 kb/s\n"), 3723.5)
        with self.assertRaises(ValueError):
            video_duration("top.mp4: Invalid data found when processing input")


if __name__ == "__main__":
    unittest.main()
