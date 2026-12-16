"""The tools every harness gives its model, which a simulator's own tool set extends.

    tools.call("write_file", {"path": "scene.xml", "text": "..."})  ->  (result, images)

- ``list_files``, ``read_file``, ``write_file``: the output folder. Paths must stay inside it, and
  the folders in :attr:`FolderTools.read_only` and the build log can be read but not written.
- ``check_scene``: :meth:`FolderTools.contract_check`, which each tool set defines for its
  simulator. ``finish`` is the same check; the loop ends the build when it passes.

A tool set adds its own tools by overriding :meth:`FolderTools.run` and passing every other name
to ``super().run``. A tool's failure is :class:`ToolError`, returned to the model as its result's
``error``; :meth:`FolderTools.call` never raises for it.
"""
from __future__ import annotations

from pathlib import Path, PurePosixPath

from ..contract import ContractError
from ..episode import Episode

#: The build log the loop writes beside the scene.
BUILD_LOG = "build_log.json"
MAX_READ_BYTES = 200_000
MAX_WRITE_BYTES = 2_000_000
MAX_LISTED = 500

#: A tool's result, and its images, each labelled: what :meth:`FolderTools.call` returns.
Images = list[tuple[str, bytes]]


def function_spec(name: str, description: str, properties: dict) -> dict:
    """A tool as a Responses function spec, every property required."""
    return {"type": "function", "name": name, "description": description, "strict": True,
            "parameters": {"type": "object", "additionalProperties": False,
                           "properties": properties, "required": list(properties)}}


class ToolError(Exception):
    """A tool's failure, returned to the model as its result."""


class FolderTools:
    """The file tools and the scene check, bound to one build's output folder and episode."""

    #: Top-level folders of the output folder the model may read but not write.
    read_only: tuple[str, ...] = ()

    def __init__(self, output_dir: Path, episode: Episode):
        self.output_dir = Path(output_dir)
        self.episode = episode
        self.joint_names = episode.joint_names

    # Files -------------------------------------------------------------------------------------

    def _path(self, relative: str, *, writing: bool = False) -> Path:
        parts = PurePosixPath(relative).parts
        if (not relative or relative.startswith("/") or "\\" in relative or ":" in relative
                or ".." in parts):
            raise ToolError(f"{relative!r} is not a path inside the output folder")
        path = self.output_dir / relative
        if not path.resolve().is_relative_to(self.output_dir.resolve()):
            raise ToolError(f"{relative!r} leads outside the output folder")
        if writing and (parts[0] in self.read_only or relative == BUILD_LOG):
            raise ToolError(f"{relative!r} is read-only")
        return path

    def list_files(self) -> dict:
        files = sorted(path.relative_to(self.output_dir).as_posix()
                       for path in self.output_dir.rglob("*") if path.is_file())
        return {"files": files[:MAX_LISTED], "more": max(0, len(files) - MAX_LISTED)}

    def read_file(self, path: str) -> dict:
        target = self._path(path)
        if not target.is_file():
            raise ToolError(f"no file {path}")
        data = target.read_bytes()
        if b"\0" in data[:4096]:
            return {"path": path, "binary": True, "bytes": len(data)}
        text = data[:MAX_READ_BYTES].decode("utf-8", errors="replace")
        return {"path": path, "text": text, "truncated": len(data) > MAX_READ_BYTES}

    def write_file(self, path: str, text: str) -> dict:
        target = self._path(path, writing=True)
        data = text.encode("utf-8")
        if len(data) > MAX_WRITE_BYTES:
            raise ToolError(f"files are limited to {MAX_WRITE_BYTES} bytes")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return {"path": path, "bytes": len(data)}

    # The scene ---------------------------------------------------------------------------------

    def contract_check(self) -> dict:
        """The structural check (:mod:`submissions.contract`) on the scene as it is now. Raises
        :class:`~submissions.contract.ContractError` with what to change. The loop's last check,
        when the model runs out of turns, uses this too."""
        raise NotImplementedError

    def check_scene(self) -> dict:
        try:
            return {"ok": True, **self.contract_check()}
        except ContractError as exc:
            raise ToolError(str(exc)) from exc

    # Dispatch ----------------------------------------------------------------------------------

    def run(self, name: str, arguments: dict) -> tuple[dict, Images]:
        """Run the tool ``name``. A tool set overrides this for its own tools."""
        if name == "list_files":
            return self.list_files(), []
        if name == "read_file":
            return self.read_file(arguments["path"]), []
        if name == "write_file":
            return self.write_file(arguments["path"], arguments["text"]), []
        if name in ("check_scene", "finish"):
            return self.check_scene(), []
        raise ToolError(f"there is no tool {name!r}")

    def call(self, name: str, arguments: dict) -> tuple[dict, Images]:
        """Run one tool. Returns its result and any images, labelled. Never raises for a tool's
        own failure: that is the result's ``error``."""
        try:
            return self.run(name, arguments)
        except ToolError as exc:
            return {"error": str(exc)}, []
        except (KeyError, TypeError) as exc:
            return {"error": f"bad arguments for {name}: {exc}"}, []
