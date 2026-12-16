"""Run RoboSimStudio's ``ctl`` on this build's live page, and stop the page.

``ctl`` is ``python -m robosimstudio_real2sim_agent``, run from the output folder with the page's run
folder ``run/``. The page runs the model's Python (``scene.py`` and ``ctl eval``), so it is started
without :data:`WITHHELD_ENV`.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

RUN = "run"
#: Environment variables the page is started without: it runs the model's Python.
WITHHELD_ENV = ("OPENAI_API_KEY",)
#: Seconds one ``ctl`` command may take: above its own longest wait (``compare``, ``check`` and
#: ``ref``, 600 s; ``up``'s first build, 300 s), with room for the command line around it.
CTL_TIMEOUT_S = 950.0
#: Seconds ``quit`` may take before the server is stopped by its process group.
QUIT_TIMEOUT_S = 60.0
#: Seconds to wait for the server's processes to exit after each signal.
STOP_WAIT_S = 30.0

#: Runs one ``ctl`` command: its arguments and a timeout in, its exit code (None when it timed out)
#: and what it printed out.
RunCtl = Callable[[list[str], float], tuple[int | None, str]]


def run_ctl(args: list[str], output_dir: Path, timeout_s: float) -> tuple[int | None, str]:
    """Run one ``ctl`` command on the page of ``output_dir``; return its exit code (None when it
    timed out) and what it printed."""
    env = {key: value for key, value in os.environ.items() if key not in WITHHELD_ENV}
    argv = [sys.executable, "-m", "robosimstudio_real2sim_agent", "--run-dir",
            str(Path(output_dir) / RUN), *args]
    try:
        done = subprocess.run(argv, cwd=output_dir, env=env, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, errors="replace", timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        partial = exc.stdout or ""
        partial = partial if isinstance(partial, str) else partial.decode(errors="replace")
        return None, partial + f"\nctl {args[0]} did not finish in {timeout_s:.0f} s"
    return done.returncode, done.stdout + done.stderr


def stop(ctl: RunCtl, output_dir: Path, progress: Callable[[str], None]) -> None:
    """``ctl quit``; if the page does not answer, stop the server's process group (``ctl up``
    starts the server in a session of its own, so its pid is the group's), and wait for it to go."""
    code, _ = ctl(["quit"], QUIT_TIMEOUT_S)
    progress(f"live page: ctl quit exited {code}")
    if code in (0, 2):  # stopped, or there was no page
        return
    try:
        group = int((Path(output_dir) / RUN / "serve.pid").read_text().strip())
    except (OSError, ValueError):
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if not _signal(group, sig):
            return
        deadline = time.monotonic() + STOP_WAIT_S
        while time.monotonic() < deadline:
            if not _signal(group, 0):
                return
            time.sleep(0.5)
    progress(f"live page: process group {group} did not exit")


def _signal(group: int, sig: int) -> bool:
    """Send ``sig`` to the process group; False when it no longer exists."""
    try:
        os.killpg(group, sig)
    except OSError:  # ProcessLookupError when it has gone
        return False
    return True
