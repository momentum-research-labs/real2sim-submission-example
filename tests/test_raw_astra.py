"""Run the reference class through a local workspace call and a completed response."""
from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

import httpx
from openai import OpenAI

from submission_example.raw_astra import RawAstra, first_request, reconstruct
from submissions import PipelineInput, Real2SimPipeline, SceneFormat


EPISODE = {
    "episode_id": "synthetic-test",
    "instruction": "Move the slider.",
    "camera_serials": {"ext2": "exterior"},
}


class RawAstraTest(unittest.TestCase):
    def test_build_with_and_without_robot_urdf(self):
        self.assertTrue(issubclass(RawAstra, Real2SimPipeline))
        for supply_robot in (False, True):
            with self.subTest(supply_robot=supply_robot), TemporaryDirectory() as tmp:
                root = Path(tmp)
                episode_path = root / "test-episode.json"
                episode_path.write_text(json.dumps(EPISODE))
                robot = root / "robot.urdf" if supply_robot else None
                if robot:
                    robot.write_text('<robot name="slider"><link name="base"/></robot>')
                inputs = PipelineInput(episode_path, robot)
                output = root / "artifacts"
                output.mkdir()
                requests, calls, summaries = [], [], []

                def exchange(request):
                    payload = json.loads(request.content)
                    requests.append(payload)
                    if len(requests) == 1:
                        items = [{"type": "function_call", "name": "workspace", "call_id": "view",
                                  "status": "completed", "arguments": json.dumps({"operation": "list", "path": "."})}]
                    else:
                        items = [{"type": "message", "content": []}]
                    return httpx.Response(200, json={"status": "completed", "output": items,
                                                     "usage": {"output_tokens": 3}})

                def client():
                    return OpenAI(api_key="offline-test", base_url="https://replay.invalid/v1",
                                  http_client=httpx.Client(transport=httpx.MockTransport(exchange)))

                class Workspace:
                    def __init__(self, episode):
                        self.episode = episode

                    def call(self, args):
                        calls.append(args)
                        return {"entries": ["scene.py"]}, None

                    def finish(self, summary):
                        summaries.append(summary)
                        path = output / "candidate.tar.gz"
                        with tarfile.open(path, "w:gz") as archive:
                            body = b"# Synthetic scene for testing the archive handoff.\n"
                            member = tarfile.TarInfo("scene.py")
                            member.size = len(body)
                            archive.addfile(member, BytesIO(body))
                        return path

                @contextmanager
                def workspace(episode, robot_urdf, output_dir):
                    self.assertEqual((episode, robot_urdf, output_dir), (inputs.episode, robot, output))
                    yield Workspace(json.loads(episode.read_text()))

                result = RawAstra(client_factory=client, workspace_factory=workspace).build(inputs, output)
                self.assertEqual(result.format, SceneFormat.PANDA10)
                self.assertEqual(result.entrypoint, Path("candidate.tar.gz"))
                with tarfile.open(result.resolve(output.rename(root / "relocated"))) as archive:
                    self.assertEqual(archive.getnames(), ["scene.py"])
                self.assertEqual(len(requests), 2)
                self.assertEqual(requests[0], first_request(EPISODE, supplied_urdf=supply_robot))
                task_data = json.loads(requests[0]["input"][0]["content"][1]["text"])["task_data"]
                self.assertEqual(task_data.get("robot_urdf"), "/out/source/robot.urdf" if supply_robot else None)
                self.assertEqual(calls, [{"operation": "list", "path": "."}])
                tool_result = requests[1]["input"][-1]
                self.assertEqual((tool_result["type"], tool_result["call_id"]), ("function_call_output", "view"))
                self.assertEqual(json.loads(tool_result["output"]), {"entries": ["scene.py"]})
                self.assertEqual(summaries, [{"status": "model_finished", "returned_responses": 2,
                                             "generated_tokens": 6, "generated_token_limit": None}])

    def test_incomplete_response_stops_the_build(self):
        def incomplete(_):
            return {"status": "incomplete", "usage": {"output_tokens": 1}, "output": []}

        with self.assertRaisesRegex(ValueError, "incomplete on turn 1"):
            reconstruct(first_request(EPISODE), incomplete, None)
