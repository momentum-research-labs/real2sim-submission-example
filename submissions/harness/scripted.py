"""A stand-in for the model: a fixed list of tool calls, one per turn, each of which must succeed.

The model loop (:func:`submissions.harness.loop.run_tool_loop`) asks its model's ``respond`` for
each turn's response. :class:`ScriptedModel` answers instead of OpenAI, in the same Responses shape:
one ``function_call`` per turn from its script, then a message with no call once the script is done.
Before each turn it reads the previous call's result from the conversation, and raises
:class:`ScriptedStepFailed`, naming the step and quoting the tool's output, when that call failed.

So a harness can run the same job, base and zip as a real build, with no model and no
``OPENAI_API_KEY``: a few minutes of GPU that show whether the packages, the simulator, its
renderer and the final check work, before paying for a run of model turns. A scripted run proves
the machinery, not the scene; the scene it writes does not resemble the recording.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

#: How a scripted run names itself: in ``build_log.json``'s ``model``, and on its first log line.
SCRIPTED_TOOL_RUN = "scripted tool run"
#: Characters of a failed tool's output quoted in the error: the end, where a traceback's reason is.
MAX_QUOTED_OUTPUT = 1500


class ScriptedStepFailed(RuntimeError):
    """A scripted tool call returned an error, a non-zero exit, or not the output it expected."""


@dataclass(frozen=True)
class Step:
    """One scripted tool call: the tool, its arguments, and, optionally, text its output must hold."""

    tool: str
    arguments: dict = field(default_factory=dict)
    expect: str | None = None

    def label(self) -> str:
        """The call as a person reads it: ``ctl snapshot --camera top``, ``write_file scene.py``."""
        if self.tool == "ctl":
            args = [arg if len(arg) <= 60 else arg[:57] + "..." for arg in self.arguments.get("args", [])]
            return " ".join(["ctl", *args])
        if "path" in self.arguments:
            return f"{self.tool} {self.arguments['path']}"
        return self.tool


def _quoted(text: str) -> str:
    text = text.strip()
    return text if len(text) <= MAX_QUOTED_OUTPUT else "…" + text[-MAX_QUOTED_OUTPUT:]


def failure(result: dict, expect: str | None) -> str | None:
    """Why a tool's result is a failure, or None when it succeeded: an ``error``, an ``exit_code``
    other than 0 (None is a command that timed out), or output without the expected text."""
    if "error" in result:
        return f"error: {_quoted(str(result['error']))}"
    if "exit_code" in result and result["exit_code"] != 0:
        return f"exit code {result['exit_code']}: {_quoted(str(result.get('output', '')))}"
    if expect is not None and expect not in str(result.get("output", "")):
        return f"its output does not contain {expect!r}: {_quoted(str(result.get('output', '')))}"
    return None


class ScriptedModel:
    """Answers each Responses request with the next step of ``steps``, after checking that the
    step before it succeeded. A harness passes it to the loop in place of the model."""

    #: The model's name, in ``build_log.json`` and the run's first progress line.
    name = SCRIPTED_TOOL_RUN

    def __init__(self, steps: list[Step]):
        self.steps = list(steps)
        self.turn = 0

    @property
    def turns(self) -> int:
        """Responses the script needs: one per step, and the closing message."""
        return len(self.steps) + 1

    def _check_previous(self, payload: dict) -> None:
        if self.turn == 0:
            return
        call_id = f"scripted-{self.turn}"
        step = self.steps[self.turn - 1]
        outputs = [item for item in payload["input"]
                   if item.get("type") == "function_call_output" and item.get("call_id") == call_id]
        if not outputs:
            raise ScriptedStepFailed(f"{SCRIPTED_TOOL_RUN}: step {self.turn} of {len(self.steps)} "
                                     f"({step.label()}) returned no result")
        try:
            result = json.loads(outputs[-1]["output"])
        except (TypeError, ValueError):
            result = {"error": f"unreadable result {outputs[-1].get('output')!r}"}
        reason = failure(result if isinstance(result, dict) else {"error": result}, step.expect)
        if reason is not None:
            raise ScriptedStepFailed(f"{SCRIPTED_TOOL_RUN}: step {self.turn} of {len(self.steps)} "
                                     f"({step.label()}) failed with {reason}")

    def respond(self, payload: dict) -> dict:
        """The next response, as the raw Responses JSON the loop parses."""
        self._check_previous(payload)
        self.turn += 1
        usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        if self.turn > len(self.steps):
            text = f"{SCRIPTED_TOOL_RUN}: all {len(self.steps)} steps succeeded"
            return {"status": "completed", "usage": usage, "output": [
                {"type": "message", "role": "assistant", "status": "completed",
                 "content": [{"type": "output_text", "text": text}]}]}
        step = self.steps[self.turn - 1]
        return {"status": "completed", "usage": usage, "output": [
            {"type": "function_call", "status": "completed", "call_id": f"scripted-{self.turn}",
             "name": step.tool, "arguments": json.dumps(step.arguments)}]}
