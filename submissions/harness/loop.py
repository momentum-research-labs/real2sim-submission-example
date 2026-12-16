"""The model loop: a model builds a scene with tools until it calls ``finish`` or runs out of budget.

    run_tool_loop(OpenAIModel(), tools, instructions=..., tool_specs=..., prompt=...,
                  limits=Limits(), harness="MyPipeline", progress=print)

It knows nothing about a simulator. Each turn it sends the conversation to the model, runs every
tool call the response makes through ``tools.call``, and sends back the results and any images. It
stops when ``finish`` passes, or at :class:`Limits`' turns, tokens or seconds, whichever comes
first; then a scene that passes ``tools.contract_check()`` is still kept, and otherwise the build
fails. Every turn is recorded in ``build_log.json`` beside the scene: the tool calls, a summary of
each result, and the tokens used.

The loop's shape (raw Responses payloads, tool results as ``function_call_output``, images as a
following user message, encrypted reasoning carried between turns with ``store=False``) is the
RawAstra reference's (``submission_example/raw_astra.py``).
"""
from __future__ import annotations

import base64
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from ..contract import ContractError
from .tools import BUILD_LOG, FolderTools


class Model(Protocol):
    """What answers each turn: :class:`OpenAIModel`, or a :class:`~.scripted.ScriptedModel`."""

    name: str

    def respond(self, payload: dict) -> dict:
        """Answer one Responses request with the raw response JSON."""
        ...


class OpenAIModel:
    """OpenAI's Responses API. Reads ``OPENAI_API_KEY``."""

    def __init__(self, name: str = "gpt-6.2-astra"):
        #: The model RawAstra uses.
        self.name = name

    def respond(self, payload: dict) -> dict:
        """Send one request; return the raw response JSON, which keeps the encrypted reasoning
        the next turn needs."""
        from openai import OpenAI

        with OpenAI(max_retries=2, timeout=1800) as client:
            return client.responses.with_raw_response.create(**payload).http_response.json()


@dataclass(frozen=True)
class Limits:
    """When the loop stops, whichever comes first."""

    #: Model responses allowed, the first included.
    turns: int = 40
    #: Input and output tokens across all responses. Every response re-reads the whole
    #: conversation, so this grows faster than the turns do.
    total_tokens: int = 3_000_000
    #: Wall-clock seconds for the whole loop; kept under the job's own time limit.
    seconds: float = 3600


def summary(result: dict) -> str:
    """A result as the build log keeps it: short."""
    text = json.dumps(result)
    return text if len(text) <= 500 else text[:500] + "…"


def _short(text: str, limit: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "…"


def _arguments(raw: object) -> str:
    """A call's arguments for the progress line: file contents shown by size, not in full."""
    try:
        arguments = json.loads(raw) if isinstance(raw, str) else {}
    except ValueError:
        return "unreadable arguments"
    if not isinstance(arguments, dict):
        return _short(str(arguments), 80)
    return ", ".join(f"{key}=<{len(value):,} chars>" if isinstance(value, str) and len(value) > 80
                     else f"{key}={json.dumps(value)}" for key, value in arguments.items())


def _data_url(image: bytes) -> str:
    """An image tool result as a data URL: JPEG by its magic bytes, else PNG."""
    kind = "jpeg" if image.startswith(b"\xff\xd8") else "png"
    return f"data:image/{kind};base64," + base64.b64encode(image).decode()


def _said(output: list[dict]) -> list[str]:
    """What the model wrote as text in one response (its reasoning comes encrypted, so not that)."""
    return [_short(part.get("text", ""), 300) for item in output if item.get("type") == "message"
            for part in item.get("content", []) if part.get("type") == "output_text" and part.get("text")]


def run_tool_loop(model: Model, tools: FolderTools, *, instructions: str, tool_specs: list[dict],
                  prompt: list[dict], limits: Limits, harness: str,
                  progress: Callable[[str], None]) -> None:
    """Run the loop until the scene is finished or the budget is spent. Returns when the build has
    a scene: ``finish`` passed, or the scene passes the check at the limit. Raises ``RuntimeError``
    when it stopped without a valid scene; whatever ``model`` or ``tools`` raise passes through.
    ``prompt`` is the first message's content; ``harness`` names the pipeline in the log."""
    output_dir, episode = tools.output_dir, tools.episode
    request = dict(model=model.name, instructions=instructions,
                   input=[{"role": "user", "content": prompt}],
                   tools=tool_specs, parallel_tool_calls=False, reasoning={"effort": "medium"},
                   max_output_tokens=128_000, include=["reasoning.encrypted_content"],
                   store=False)
    log: dict = {"harness": harness, "model": model.name,
                 "limits": {"turns": limits.turns, "tokens": limits.total_tokens,
                            "seconds": limits.seconds},
                 "turns": [], "tokens": 0}
    started = time.monotonic()
    progress(f"{model.name}: building a scene for {len(episode.joint_names)} joints and "
             f"{len(episode.cameras)} cameras; log in {output_dir / BUILD_LOG}")
    try:
        stopped = f"the turn limit ({limits.turns})"
        for number in range(1, limits.turns + 1):
            if time.monotonic() - started > limits.seconds:
                stopped = f"the time limit ({limits.seconds} s)"
                break
            response = model.respond(request)
            usage = response.get("usage") or {}
            log["tokens"] += int(usage.get("total_tokens") or 0)
            turn: dict = {"usage": usage, "calls": []}
            log["turns"].append(turn)
            progress(f"turn {number}/{limits.turns} at {time.monotonic() - started:.0f} s: "
                     f"{int(usage.get('total_tokens') or 0):,} tokens, {log['tokens']:,} in all")
            for text in _said(response["output"]):
                progress(f"  model: {text}")
            request["input"].extend(response["output"])
            calls = [item for item in response["output"] if item.get("type") == "function_call"
                     and item.get("status", "completed") == "completed"]
            if not calls:
                request["input"].append({"role": "user", "content": [{"type": "input_text", "text":
                    "Keep working with the tools, and call finish when the scene is done."}]})
            for call in calls:
                try:
                    arguments = json.loads(call["arguments"])
                except (TypeError, ValueError):
                    result, images = {"error": "the arguments are not JSON"}, []
                else:
                    result, images = tools.call(call["name"], arguments)
                turn["calls"].append({"tool": call["name"], "result": summary(result)})
                progress(f"  {call['name']}({_arguments(call.get('arguments'))})"
                         f"{len(images) and f' [{len(images)} images]' or ''} -> {_short(summary(result))}")
                request["input"].append({"type": "function_call_output", "call_id": call["call_id"],
                                         "output": json.dumps(result)})
                for label, image in images:
                    request["input"].append({"role": "user", "content": [
                        {"type": "input_text", "text": label},
                        {"type": "input_image", "detail": "high", "image_url": _data_url(image)}]})
                if call["name"] == "finish" and "error" not in result:
                    log["finished"] = "the model called finish"
                    return
            (output_dir / BUILD_LOG).write_text(json.dumps(log, indent=2))
            if log["tokens"] >= limits.total_tokens:
                stopped = f"the token limit ({limits.total_tokens})"
                break
        # Out of budget: a scene that passes is still a result.
        try:
            log["checked"] = tools.contract_check()
        except ContractError as exc:
            log["finished"] = f"stopped at {stopped} without a valid scene"
            raise RuntimeError(f"stopped at {stopped} without a valid scene: {exc}") from exc
        log["finished"] = f"stopped at {stopped}; kept the scene, which passes the contract"
    finally:
        (output_dir / BUILD_LOG).write_text(json.dumps(log, indent=2))
        progress(f"{log.get('finished', 'stopped')} after {len(log['turns'])} turns and "
                 f"{log['tokens']:,} tokens")
