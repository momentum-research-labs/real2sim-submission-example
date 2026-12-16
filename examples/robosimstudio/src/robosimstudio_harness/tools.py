"""The tools the RoboSimStudio harness's model works with on the live page.

- ``list_files``, ``read_file``, ``write_file``: the output folder, which is the live page's folder
  (:class:`submissions.harness.tools.FolderTools`). ``robot/`` and ``ref/`` are read-only.
- ``ctl``: one of RoboSimStudio's own ``./ctl`` commands (:data:`CTL_COMMANDS`) on this build's page.
  The pictures it writes come back as images.
- ``check_scene`` and ``finish``: the structural check, run inside the page's process on the page's
  own scene (:meth:`RoboSimStudioTools.contract_check`).

When a command fails because the page's process can no longer use the GPU, or has gone, the page is
restarted (:data:`PAGE_BROKEN`, :data:`MAX_PAGE_RESTARTS`) and the result tells the model.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

from submissions.contract import ContractError, judge
from submissions.episode import Episode
from submissions.harness.tools import FolderTools, Images, ToolError, function_spec

from .live_page import CTL_TIMEOUT_S, RUN, RunCtl

SCENE = "scene.py"
ROBOT = "robot"
REF = "ref"
#: The ``ctl`` commands the model may run. ``up`` and ``quit`` are the harness's own; ``show`` posts
#: to a page nobody watches; ``play``, ``pause`` and ``resume`` drive routines and stepping, which
#: building a scene does not need.
CTL_COMMANDS = ("status", "reload", "snapshot", "compare", "check", "ref", "log", "catalog", "eval",
                "run", "reset")
#: Options that would point ``ctl`` at another page than this build's.
CTL_REFUSED_OPTIONS = ("--run-dir", "--sock")
MAX_CTL_OUTPUT = 20_000
MAX_CTL_IMAGES = 4
MAX_IMAGE_BYTES = 8_000_000

_PICTURE = re.compile(r"[^\s'\",()]+\.(?:png|jpe?g)")

#: What a failed command prints when the page's process can no longer use the GPU, or has gone. A
#: CUDA error such as an illegal memory access breaks the process's CUDA context for good: every
#: later GPU call in it fails, often as "Failed to allocate … on device 'cuda:0'", and only a new
#: process recovers. Two 40-turn runs spent their last turns on such a page (job-7abc8882812e,
#: job-18fd9c21158e).
PAGE_BROKEN = re.compile(r"CUDA error|illegal memory access|Failed to allocate .* on device|ctl: no server at")
_GPU_FAULT = re.compile(r"CUDA error|illegal memory access")
#: Restarts in one build. A scene that breaks the page every time it loads stops being restarted.
MAX_PAGE_RESTARTS = 3
#: Told to the model after a GPU fault. RoboSimStudio sizes MuJoCo-Warp's contact and constraint
#: buffers (``nconmax``, ``njmax``) at 2048 because "an overflow escalates into an illegal memory
#: access" (``robosimstudio.engines.newton``); ``rss.MUJOCO_500HZ`` sets both to 512.
CONTACT_BUFFERS = (
    "An illegal memory access in the physics step is most often MuJoCo-Warp overflowing its contact "
    "or constraint buffers. rss.MUJOCO_500HZ sizes them at 512 (nconmax and njmax; RoboSimStudio's "
    "own default is 2048). If the scene uses it, raise both, for example "
    "physics=rss.MUJOCO_500HZ.with_backend(\"*\", rss.backend(\"mujoco\", nconmax=4096, njmax=4096, "
    "enable_multiccd=True)), keep the objects the robot does not handle fixed, and start the robot "
    "clear of the table and the objects.")
#: Restarts the page: ``ctl quit`` (or stopping its processes), then ``ctl up``. Returns ``up``'s
#: exit code (None when it timed out) and what it printed.
RestartPage = Callable[[], tuple[int | None, str]]

TOOLS = [
    function_spec("list_files", "List the files in the folder.", {}),
    function_spec("read_file", "Read a text file in the folder.",
                  {"path": {"type": "string", "description": "a path relative to the folder"}}),
    function_spec("write_file", f"Write a text file in the folder, replacing it. {ROBOT}/ and {REF}/ are "
                                "read-only.",
                  {"path": {"type": "string", "description": "a path relative to the folder"},
                   "text": {"type": "string"}}),
    function_spec("ctl", "Run one RoboSimStudio ./ctl command on the live page, as its argument list "
                         f"(the first is the command: {', '.join(CTL_COMMANDS)}). Returns its exit code "
                         f"and output; the pictures it writes under {RUN}/ come back as images.",
                  {"args": {"type": "array", "items": {"type": "string"}}}),
    function_spec("check_scene", f"Check {SCENE} against the contract the job checks at the end.", {}),
    function_spec("finish", f"End the build with {SCENE}. It must pass check_scene.", {}),
]

#: What ``ctl eval`` runs on the page to probe its scene: the page's ``sim`` and the file's
#: ``JOINTS``, in the file's own namespace. The report comes back as one marked line.
PROBE_ON_PAGE = ("import json as _json\n"
                 "from submissions.contract import probe_live as _probe_live\n"
                 "print('REAL2SIM_REPORT ' + _json.dumps(_probe_live(sim, globals().get('JOINTS'))))")
_REPORT = re.compile(r"REAL2SIM_REPORT (\{.*\})")


def tail(text: str, limit: int = 1500) -> str:
    """The end of what ``ctl`` printed, where a traceback's reason is."""
    text = text.strip()
    return text if len(text) <= limit else "…" + text[-limit:]


class RoboSimStudioTools(FolderTools):
    """The file tools, ``ctl`` on the live page, and the structural check there."""

    read_only = (ROBOT, REF)

    def __init__(self, output_dir: Path, episode: Episode, run_ctl: RunCtl,
                 restart_page: RestartPage | None = None):
        super().__init__(output_dir, episode)
        self.run_ctl = run_ctl
        self.restart_page = restart_page
        self.page_restarts = 0

    def restart_if_broken(self, code: int | None, text: str) -> str | None:
        """When a command failed because the page's process is broken (:data:`PAGE_BROKEN`),
        restart the page and return what to tell the model; None otherwise. After
        :data:`MAX_PAGE_RESTARTS` restarts the page is left as it is, and the model is told so."""
        if code == 0 or self.restart_page is None or not PAGE_BROKEN.search(text):
            return None
        if self.page_restarts >= MAX_PAGE_RESTARTS:
            return (f"The live page is broken and was already restarted {MAX_PAGE_RESTARTS} times in "
                    "this build, so it is not restarted again: ctl and check_scene will keep failing.")
        self.page_restarts += 1
        up_code, up_text = self.restart_page()
        told = (f"The live page's process was broken, so it was restarted (restart {self.page_restarts} "
                f"of {MAX_PAGE_RESTARTS}): ctl up exited {up_code}"
                + ("" if up_code == 0 else f": {tail(up_text, 600)}")
                + f". Your files are unchanged; the new page loads {SCENE} as it is now.")
        if _GPU_FAULT.search(text):
            told += " " + CONTACT_BUFFERS
        return told

    def contract_check(self) -> dict:
        """The structural check, run on the live page: the page rebuilds ``scene.py``, then the
        probe runs inside the page's process against the page's own scene, and the page is reset
        after.

        Probing in this process would build a second copy of the scene, with a second renderer,
        beside the page's. On a 16 GB machine that stopped a 40-turn run at turn 37
        (job-3d5f728a9501). The page builds ``scene.py`` the way the job's check does
        (``control_mode="joint_position"`` and the file's ``BUILD``), and the job's own check, after
        the page is stopped, still opens the file from scratch."""
        code, text = self.run_ctl(["reload"], CTL_TIMEOUT_S)
        if code != 0:
            raise ContractError(_with_note(f"the scene did not open: {tail(text)}",
                                           self.restart_if_broken(code, text)))
        try:
            code, text = self.run_ctl(["eval", PROBE_ON_PAGE], CTL_TIMEOUT_S)
        finally:
            self.run_ctl(["reset"], CTL_TIMEOUT_S)
        found = _REPORT.search(text)
        if code != 0 or found is None:
            raise ContractError(_with_note(f"the check could not run on the live page: {tail(text)}",
                                           self.restart_if_broken(code, text)))
        return judge(json.loads(found.group(1)), joint_names=self.joint_names)

    def _pictures(self, text: str) -> Images:
        """The pictures ``text`` names that the page wrote: PNGs under ``run/``, and the contact
        sheet ``ref/contact.jpg``."""
        root = self.output_dir.resolve()
        run, contact = root / RUN, root / REF / "contact.jpg"
        found: list[Path] = []
        for match in _PICTURE.findall(text):
            path = Path(match)
            path = (path if path.is_absolute() else root / path).resolve()
            wanted = ((path.suffix == ".png" and path.is_relative_to(run)) or path == contact)
            if wanted and path not in found and path.is_file() and path.stat().st_size <= MAX_IMAGE_BYTES:
                found.append(path)
        return [(path.relative_to(root).as_posix(), path.read_bytes()) for path in found[:MAX_CTL_IMAGES]]

    def ctl(self, args: list[str]) -> tuple[dict, Images]:
        args = [str(arg) for arg in args]
        if not args or args[0] not in CTL_COMMANDS:
            raise ToolError(f"ctl runs one of {', '.join(CTL_COMMANDS)}; "
                            f"{args[0] if args else 'nothing'!r} is not available here")
        refused = [arg for arg in args if arg.split("=", 1)[0] in CTL_REFUSED_OPTIONS]
        if refused:
            raise ToolError(f"{refused[0]} is not available: ctl works on this build's page")
        code, text = self.run_ctl(args, CTL_TIMEOUT_S)
        result: dict = {"exit_code": code}
        if len(text) > MAX_CTL_OUTPUT:
            half = MAX_CTL_OUTPUT // 2
            result["output"] = text[:half] + f"\n… {len(text) - MAX_CTL_OUTPUT:,} characters cut …\n" + text[-half:]
        else:
            result["output"] = text
        note = self.restart_if_broken(code, text)
        if note:
            result["page"] = note
        return result, self._pictures(text)

    def run(self, name: str, arguments: dict) -> tuple[dict, Images]:
        if name == "ctl":
            return self.ctl(list(arguments["args"]))
        return super().run(name, arguments)


def _with_note(message: str, note: str | None) -> str:
    return message if note is None else f"{message}\n{note}"
