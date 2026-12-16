"""The RoboSimStudio harness with a fixed list of tool calls in place of the model.

:class:`ScriptedRoboSimStudioPipeline` runs the same job, base, zip and loop as
:class:`~robosimstudio_harness.pipeline.RoboSimStudioPipeline`; only the model differs
(:class:`submissions.harness.scripted.ScriptedModel` over :func:`scripted_steps`). Each call must
succeed: a check of the job's packages, the live page, its renderer and the final check, in a few
minutes of GPU and no tokens. Package it with ``[tool.real2sim]`` naming this class and asking for
no secrets.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from submissions import PipelineInput
from submissions.episode import Episode
from submissions.harness.loop import Model
from submissions.harness.scripted import SCRIPTED_TOOL_RUN, ScriptedModel, ScriptedStepFailed, Step

from .pipeline import RoboSimStudioPipeline
from .tools import REF, ROBOT, SCENE, tail

#: The camera a scripted scene adds when the episode recorded none; the check needs one.
SCRIPTED_CAMERA = "head"
#: What the scripted ``ctl eval`` prints, so the run can tell the code ran on the page.
SCRIPTED_EVAL_OUTPUT = "scripted eval 42"
#: The one arm of a scripted scene.
SCRIPTED_ARM = "arm"


def scripted_scene(urdf_name: str, episode: Episode) -> str:
    """A ``scene.py`` the check accepts, written from what the harness gives the model: the robot
    from its URDF on the floor (the ``void`` cell), one arm driving every recorded joint in episode
    order, and one camera per recorded camera (or one named :data:`SCRIPTED_CAMERA`).

    One arm, not one per limb: RoboSimStudio offers ``joint_position`` control only when every arm
    has the same number of joints, so an episode with limbs of 7, 2 and 1 joints built a scene the
    job's check could not drive (job-a348bb55e60e: "control_mode 'joint_position' is not among the
    modes this scene supports"). The 40-turn scene that passed (job-cf89fc08c6db) has one arm too.
    It shows that the page builds and renders a scene of this robot; it does not resemble the
    recording."""
    arm = f"rss.ArmSpec(name={SCRIPTED_ARM!r}, joint_names={tuple(episode.joint_names)!r})"
    cameras = "".join(
        f"scene.add(rss.CameraSpec(name={name!r}, eye=(1.5, 0.0, 1.2), look_at=(0.0, 0.0, 0.5)))\n"
        for name in sorted(episode.cameras) or [SCRIPTED_CAMERA])
    return f'''"""Written by the scripted tool run: the robot on the floor, and a camera looking at it."""
from pathlib import Path

import robosimstudio as rss

JOINTS = {episode.joint_names!r}

scene = rss.Scene(cell="void", name="scripted")  # void: the floor and nothing else
scene.add(rss.robot(
    asset=str(Path(__file__).parent / "{ROBOT}" / "{urdf_name}"),
    arms=[{arm}],
    at=(0.0, 0.0, 0.0)))
{cameras}'''


def scripted_steps(urdf_name: str, episode: Episode) -> list[Step]:
    """The scripted run's tool calls, in order: every tool the model has except ``finish`` (which
    is ``check_scene`` under another name), on the live page. After them the loop runs its own
    final check, as it does when a model runs out of turns."""
    camera = min(episode.cameras, default=SCRIPTED_CAMERA)
    steps = [Step("list_files"),
             Step("read_file", {"path": SCENE}),
             Step("ctl", {"args": ["status"]}),
             Step("write_file", {"path": SCENE, "text": scripted_scene(urdf_name, episode)}),
             Step("ctl", {"args": ["reload"]})]
    if episode.cameras:  # stills of the recording: RoboSimStudio's video reader
        video = f"{REF}/{camera}{Path(episode.cameras[camera]).suffix}"
        steps.append(Step("ctl", {"args": ["ref", "frames", video]}))
    steps += [Step("ctl", {"args": ["snapshot", "--camera", camera]}),  # starts the renderer
              Step("ctl", {"args": ["eval", "print('scripted eval', 6 * 7)"]}, expect=SCRIPTED_EVAL_OUTPUT),
              Step("check_scene")]
    return steps


class ScriptedRoboSimStudioPipeline(RoboSimStudioPipeline):
    """The RoboSimStudio harness with a fixed list of tool calls in place of the model.

    The first call that fails (a tool error, a non-zero ``ctl`` exit, or a page that did not start)
    stops the build with :class:`~submissions.harness.scripted.ScriptedStepFailed`, naming the step
    and quoting its output. When every call succeeds, the loop stops at its turn limit (one turn
    per call and a closing message) and runs its final check, which keeps the scene.
    ``build_log.json`` names the model "scripted tool run". Needs no ``OPENAI_API_KEY``."""

    def model(self, inputs: PipelineInput, episode: Episode) -> Model:
        if inputs.robot_urdf is None:
            raise ValueError(f"{type(self).__name__} needs the robot's URDF")
        script = ScriptedModel(scripted_steps(Path(inputs.robot_urdf).name, episode))
        self.limits = replace(self.limits, turns=script.turns)
        self.progress(f"{SCRIPTED_TOOL_RUN}: {len(script.steps)} fixed tool calls, no model; "
                      "each must succeed")
        return script

    def page_started(self, exit_code: int | None, output: str) -> None:
        if exit_code != 0:
            raise ScriptedStepFailed(f"{SCRIPTED_TOOL_RUN}: the live page did not start: ctl up "
                                     f"exited {exit_code}: {tail(output)}")
