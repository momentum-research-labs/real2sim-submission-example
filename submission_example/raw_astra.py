"""A Real2Sim submission using the original Panda10 Raw Astra construction loop."""
from __future__ import annotations

import base64
from collections.abc import Callable
from contextlib import AbstractContextManager
import json
from pathlib import Path
from typing import TYPE_CHECKING

from submissions import PipelineInput, PipelineOutput, Real2SimPipeline, SceneFormat

from .astra_workspace import Workspace, raw_workspace

if TYPE_CHECKING:
    from openai import OpenAI


def _open_client() -> OpenAI:
    from openai import OpenAI
    return OpenAI(max_retries=0, timeout=1800)


class RawAstra(Real2SimPipeline):
    """Reconstruct a prepared Panda10 episode and export its native candidate archive."""

    def __init__(
        self,
        *,
        client_factory: Callable[[], OpenAI] = _open_client,
        workspace_factory: Callable[[Path, Path | None, Path], AbstractContextManager[Workspace]] = raw_workspace,
    ) -> None:
        self._client_factory = client_factory
        self._workspace_factory = workspace_factory

    def build(self, inputs: PipelineInput, output_dir: Path) -> PipelineOutput:
        with (self._client_factory() as client,
              self._workspace_factory(inputs.episode, inputs.robot_urdf, output_dir) as workspace):
            request = first_request(workspace.episode, supplied_urdf=inputs.robot_urdf is not None)

            def respond(payload):
                # The next turn needs every output item, including encrypted reasoning.
                return client.responses.with_raw_response.create(**payload).http_response.json()

            archive = workspace.finish(reconstruct(request, respond, workspace))
        return PipelineOutput(format=SceneFormat.PANDA10, entrypoint=archive.relative_to(output_dir))


MODEL = "gpt-6.2-astra"
INSTRUCTIONS = (
    "You are a coding agent. Reconstruct the supplied episode using the available "
    "file, process, image and simulator tools. Consult simulator API/reference documentation "
    "as needed. Construction-agent instructions and reconstruction skills are not supplied "
    "in this condition."
)
WORKSPACE = {
    "type": "function", "name": "workspace", "strict": True,
    "description": (
        "Read/write files, list files, execute an argv process, or open a PNG/JPEG image in the cloud workspace. "
        "The working directory is /out/upstream/examples/live. Relative paths are resolved from there; "
        "ancestor repository files are readable. exec returns stdout/stderr; image returns image bytes through the host."
    ),
    "parameters": {
        "type": "object", "additionalProperties": False,
        "properties": {
            "operation": {"type": "string", "enum": ["read", "write", "list", "exec", "image"]},
            "path": {"type": ["string", "null"]}, "text": {"type": ["string", "null"]},
            "argv": {"type": ["array", "null"], "items": {"type": "string"}},
        },
        "required": ["operation", "path", "text", "argv"],
    },
}


def first_request(episode, *, supplied_urdf=False):
    camera = episode["camera_serials"]["ext2"]
    task = (
        "Set up environment for https://github.com/robosimstudio/robosimstudio\n"
        f"and create a simulation environment for {episode['instruction']}\n"
        "based on the video at /out/upstream/examples/live/ref/real.mp4.\n"
        f"Name the reconstructed exterior reference camera {camera!r} so its recorded view can be paired during evaluation."
    )
    inputs = {
        "episode_id": episode["episode_id"], "evaluation_camera_serial": camera,
        "source_trajectory": "/out/source/trajectory.h5", "source_camera_annotations": "/out/source/annotations.json",
        "decoded_reference_frames": "/out/upstream/examples/live/ref/", "derived_command_data": "/out/dataset-commands.json",
        "original_source_manifest": "/out/source/source-manifest.json", "upstream_repository": "/out/upstream",
        "source_episode_contract": "/out/source/episode.json",
    }
    if supplied_urdf:
        inputs["robot_urdf"] = "/out/source/robot.urdf"
    content = [{"type": "input_text", "text": task},
               {"type": "input_text", "text": json.dumps({"task_data": inputs}, sort_keys=True)}]
    return dict(model=MODEL, instructions=INSTRUCTIONS, input=[{"role": "user", "content": content}],
                reasoning={"effort": "medium"}, max_output_tokens=128000, tools=[WORKSPACE],
                parallel_tool_calls=False, include=["reasoning.encrypted_content"], store=False, service_tier="default")


def reconstruct(request, respond, workspace):
    """Apply Astra's workspace calls and send their results back until the model finishes."""
    turns = 0
    output_tokens = 0
    while True:
        response = respond(request)
        turns += 1
        output_tokens += response["usage"]["output_tokens"]
        request["input"].extend(response["output"])
        calls = [item for item in response["output"] if item["type"] == "function_call"
                 and item.get("status", "completed") == "completed"]
        if not calls:
            if response["status"] != "completed":
                raise ValueError(f"Astra stopped with {response['status']} on turn {turns}")
            return dict(status="model_finished", returned_responses=turns, generated_tokens=output_tokens,
                        generated_token_limit=None)
        for call in calls:
            if call["name"] != "workspace":
                raise ValueError(f"unexpected Astra tool: {call['name']}")
            try:
                arguments = {k: v for k, v in json.loads(call["arguments"]).items() if v is not None}
            except (ValueError, AttributeError):
                result, image = {"error": "invalid tool arguments"}, None
            else:
                result, image = workspace.call(arguments)
            request["input"].append(dict(type="function_call_output", call_id=call["call_id"], output=json.dumps(result)))
            if image is not None:
                uri = "data:" + result["mime_type"] + ";base64," + base64.b64encode(image).decode("ascii")
                request["input"].append({"role": "user", "content": [{"type": "input_image", "detail": "high", "image_url": uri}]})
