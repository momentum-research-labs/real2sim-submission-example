"""The RoboSimStudio harness: a model rebuilds the recorded scene in RoboSimStudio, on its live page.

It runs the shared model loop (:func:`submissions.harness.loop.run_tool_loop`: the same limits,
progress lines and ``build_log.json`` as the minimal harness) with RoboSimStudio's own tools
(:mod:`.tools`):

1. The robot's folder is copied to ``robot/`` and each recorded camera's video to
   ``ref/<camera>.<ext>``. ``scene.py`` starts as RoboSimStudio's starter scene
   (``docs/scene.py.txt``) with ``JOINTS`` set to the recorded joints.
2. RoboSimStudio's live page is started on ``scene.py`` (``ctl up --hold``, its run folder
   ``run/``). It rebuilds the scene on every save of the file.
3. The model edits ``scene.py`` and runs RoboSimStudio's own commands on the page through the
   ``ctl`` tool: snapshots, comparisons with stills of the recording (``ref frames``), the gate
   (``check``), and Python against the live scene (``eval``). It sees the pictures they write.
4. ``check_scene`` is the structural check on the scene, as the job checks it; ``finish`` ends the
   build once it passes. A page whose process breaks is restarted (:mod:`.tools`), and the page
   is stopped (``ctl quit``) whenever the loop ends.

The model's instructions carry RoboSimStudio's ``AGENTS.md``, its ``real-to-sim`` skill and the
live page's ``REFERENCE.md``, vendored unchanged in ``docs/`` (Apache-2.0).

A build renders with RoboSimStudio's tiled renderer, not RTX (:data:`RENDERER`).
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from submissions import PipelineInput, PipelineOutput, Real2SimPipeline, SceneFormat
from submissions.contract import GRIPPER_ACTUATOR
from submissions.episode import Episode, read_episode
from submissions.harness.loop import Limits, Model, OpenAIModel, run_tool_loop
from submissions.harness.prompt import first_message

from . import live_page
from .live_page import CTL_TIMEOUT_S, RUN
from .tools import MAX_CTL_OUTPUT, MAX_PAGE_RESTARTS, REF, ROBOT, SCENE, TOOLS, RoboSimStudioTools

DOCS = Path(__file__).with_name("docs")
#: The environment variable RoboSimStudio reads to choose its renderer, before it looks at the
#: machine: ``robosimstudio.solvers.render.choose_renderer``. With it naming ``tiled``, RTX (the
#: OVRTX path tracer) is never built or imported.
RENDERER_ENV = "ROBOSIMSTUDIO_RENDERER"
#: The renderer a build uses unless the job's environment names another: ``tiled``, Newton's tiled
#: ray tracer, which draws the colliders only (no room, materials or lights). On 16 GB GPU
#: machines the RTX renderer's start-up ran on the CPU and grew host memory until the machine ran
#: out: job-e60415688e76 reached 13.6 GB after 12 minutes with the GPU idle, and in job-6010b8eaee7d
#: a failed RTX start broke the page's CUDA context ("Failed to allocate 12 bytes on device
#: 'cuda:0'"). Set ``ROBOSIMSTUDIO_RENDERER=rtx`` in the job's environment to choose RTX anyway.
RENDERER = "tiled"


INSTRUCTIONS = f"""You rebuild recorded robot episodes as RoboSimStudio scenes.

You are given the robot's URDF, the list of its files, what the robot was asked to do, a summary
of its recorded joint telemetry, and frames from its cameras. Edit {SCENE} so it recreates the
scene the robot worked in: the robot, the surface it works on, and the objects it handles, placed
and sized as the frames show them.

Your folder is the live page's folder (examples/live/ in the documents below): {SCENE}, {ROBOT}/
(the robot's URDF and meshes, read-only), {REF}/ (one video per recorded camera,
<camera>.<ext>, read-only; `ref frames` writes its stills here) and {RUN}/ (what the page writes).
The live page is already up on {SCENE}, started with `up --hold`, so a rebuild lands paused. Every
`./ctl <command> ...` in the documents is the ctl tool with args ["<command>", ...]; `up`, `quit`
and `show` are not available. Paths you give ctl are relative to your folder. RoboSimStudio is
installed as a package, without its repository's examples/ and docs/: read a module the documents
link to with ctl ["eval", "import inspect, <module>; print(inspect.getsource(<module>))"].

The page renders with RoboSimStudio's tiled renderer (`tiled`), not `rtx`: the path tracer is turned
off on these machines. Snapshots and comparisons show the scene's collision shapes, without the room,
materials or lights the documents' pictures have; judge placement and size, not looks. Do not pass
`renderer` in `BUILD` or set {RENDERER_ENV}: a renderer named in code replaces `tiled`.

Requirements:
- {SCENE} follows the live page's contract: when it has run, `scene` is an `rss.Scene` (or it binds
  a built `sim`). The job builds it with `scene.build(control_mode="joint_position", **BUILD)`.
- The robot comes from its URDF:
  `rss.robot(asset=str(Path(__file__).parent / "{ROBOT}" / "<file>.urdf"), arms=[rss.ArmSpec(name=...,
  joint_names=(...), ee_body_name=...)])`. A relative asset path is looked up in RoboSimStudio's own
  asset folders, so give the absolute one. Place the robot's base where the frames show it.
- `JOINTS` lists the arm joints the scene drives, by the last part of each joint's label: the
  recorded joints first, exactly in the order given, then any other arm joints. No joint is named
  "{GRIPPER_ACTUATOR}".
- One camera per recorded camera, named exactly after it, placed to see what it saw.
- Objects the robot handles are in the scene at the size and place the frames show, each with a
  name.
- The scene builds and stays still when left alone.

Work with the tools:
- write_file {SCENE}; the page rebuilds it. ctl ["status"] shows the last error.
- If the page's process breaks (a CUDA error, or the page is gone), the harness restarts it, up to
  {MAX_PAGE_RESTARTS} times; the tool's result says so and what to change.
- ctl ["ref", "frames", "{REF}/<camera>.<ext>", ...] for stills of the recording, then
  ctl ["snapshot", "--camera", "<camera>", "--beside", "{REF}/<still>"], "compare" and
  "check" to measure the scene against them. The pictures they write come back to you as images.
- check_scene runs the contract the job checks at the end. Call finish when {SCENE} passes it and
  matches the recording as well as you can make it. You have a limited number of turns; spend them
  on what the comparison shows is most wrong.

RoboSimStudio's documents follow.

=== AGENTS.md ===
{{agents}}

=== .claude/skills/real-to-sim/SKILL.md ===
{{skill}}

=== examples/live/REFERENCE.md ===
{{reference}}
"""


def instructions() -> str:
    """The model's standing instructions, with RoboSimStudio's documents filled in."""
    return (INSTRUCTIONS.replace("{agents}", (DOCS / "AGENTS.md").read_text())
            .replace("{skill}", (DOCS / "SKILL.md").read_text())
            .replace("{reference}", (DOCS / "REFERENCE.md").read_text()))


def starter_scene(joint_names: list[str]) -> str:
    """RoboSimStudio's starter ``scene.py`` with ``JOINTS`` set to the recorded joints."""
    starter = (DOCS / "scene.py.txt").read_text()
    joints = (
        "\n# The structural check on top of the live page's contract (RoboSimStudioSimulation): JOINTS\n"
        "# lists the arm joints the scene drives, by the last part of each joint's label. The\n"
        "# recorded joints come first, in this order; other arm joints of the robot may follow.\n"
        f"JOINTS = {list(joint_names)!r}\n")
    marker = '\nif __name__ == "__main__":'
    if marker in starter:
        head, tail = starter.split(marker, 1)
        return head.rstrip("\n") + "\n" + joints + "\n" + marker + tail
    return starter.rstrip("\n") + "\n" + joints


class RoboSimStudioPipeline(Real2SimPipeline):
    """A model rebuilds the scene in RoboSimStudio on its live page until it passes the check."""

    #: When the model loop stops.
    limits = Limits()
    #: Frames sent per camera in the first message, spread over the episode.
    frames_per_camera = 3

    def model(self, inputs: PipelineInput, episode: Episode) -> Model:
        """What answers each turn: OpenAI's model RawAstra uses."""
        return OpenAIModel()

    def progress(self, line: str) -> None:
        """Report one step of the build as it happens; on stderr, so a run shows what it is doing."""
        print(line, file=sys.stderr, flush=True)

    def run_ctl(self, args: list[str], output_dir: Path, timeout_s: float) -> tuple[int | None, str]:
        """Run one ``ctl`` command on this build's page (:func:`.live_page.run_ctl`)."""
        return live_page.run_ctl(args, output_dir, timeout_s)

    def page_started(self, exit_code: int | None, output: str) -> None:
        """Called once ``ctl up`` has returned, before the loop. The model is told how it went, so
        a page that did not start is not an error here."""

    def build(self, inputs: PipelineInput, output_dir: Path) -> PipelineOutput:
        """Build with :data:`RENDERER_ENV` set to :data:`RENDERER` in this process unless it is
        already set. Every RoboSimStudio scene of the build inherits it: the live page (``ctl up``
        starts its server from ``ctl``, which :meth:`run_ctl` starts from here), each ``ctl``
        command, and the job's final check, which opens ``scene.py`` in this process after the
        build returns."""
        os.environ.setdefault(RENDERER_ENV, RENDERER)
        if inputs.robot_urdf is None:
            raise ValueError(f"{type(self).__name__} needs the robot's URDF")
        output_dir = Path(output_dir)
        episode = read_episode(inputs.episode)
        model = self.model(inputs, episode)
        shutil.copytree(Path(inputs.robot_urdf).parent, output_dir / ROBOT)
        (output_dir / REF).mkdir()
        for name, video in sorted(episode.cameras.items()):
            shutil.copyfile(video, output_dir / REF / f"{name}{Path(video).suffix}")
        (output_dir / SCENE).write_text(starter_scene(episode.joint_names))

        def ctl(args: list[str], timeout_s: float) -> tuple[int | None, str]:
            return self.run_ctl(args, output_dir, timeout_s)

        def start_page() -> tuple[int | None, str]:
            return ctl(["up", "--scene", str(output_dir / SCENE), "--hold"], CTL_TIMEOUT_S)

        def restart_page() -> tuple[int | None, str]:
            live_page.stop(ctl, output_dir, self.progress)
            code, text = start_page()
            self.progress(f"live page: restarted, ctl up exited {code}")
            return code, text

        tools = RoboSimStudioTools(output_dir, episode, ctl, restart_page)
        try:
            code, text = start_page()
            self.progress(f"live page: ctl up exited {code}")
            self.page_started(code, text)
            prompt = first_message(Path(inputs.robot_urdf), output_dir / ROBOT, episode, self.limits,
                                   self.frames_per_camera)
            references = sorted(path.relative_to(output_dir).as_posix()
                                for path in (output_dir / REF).iterdir())
            prompt[3:3] = [
                {"type": "input_text", "text": "Recorded videos:\n" + "\n".join(references)},
                {"type": "input_text", "text": f"{SCENE} as it starts:\n" + (output_dir / SCENE).read_text()},
                {"type": "input_text", "text": f"ctl up exited {code}:\n" + text[-MAX_CTL_OUTPUT:]},
            ]
            run_tool_loop(model, tools, instructions=instructions(), tool_specs=TOOLS, prompt=prompt,
                          limits=self.limits, harness=type(self).__name__, progress=self.progress)
        finally:
            live_page.stop(ctl, output_dir, self.progress)
        return PipelineOutput(SceneFormat.ROBOSIMSTUDIO, Path(SCENE))
