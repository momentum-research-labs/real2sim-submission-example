"""The minimal harness: a model builds a MuJoCo scene with tools, and looks at what it built.

No simulator but MuJoCo, and no shell. The model works in the shared loop of tool calls
(:func:`submissions.harness.loop.run_tool_loop`) with the tools in :mod:`.tools`:

1. The robot's folder (its URDF and the meshes beside it) is copied into the output as ``robot/``.
2. The model gets the URDF, the list of the robot's files, the instruction, a summary of the
   recorded telemetry and a few frames from each camera. It converts the robot to MuJoCo itself and
   writes ``scene.xml``, its meshes referred to under ``robot/``.
3. It checks the scene against the structural check, renders it, and compares it with the
   recording: the recorded camera frames beside its own cameras, and how closely each joint follows
   the recorded targets. It changes the scene and looks again until it calls ``finish`` with a
   scene that passes.

The loop stops at :attr:`MinimalMujocoPipeline.limits`; a scene that passes then is kept, and
otherwise the build fails. Every turn is recorded in ``build_log.json`` beside the scene.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

from submissions import PipelineInput, PipelineOutput, Real2SimPipeline, SceneFormat
from submissions.contract import GRIPPER_ACTUATOR
from submissions.episode import read_episode
from submissions.harness.loop import Limits, Model, OpenAIModel, run_tool_loop
from submissions.harness.prompt import first_message

from .tools import MAX_COMPARE_TIMES, ROBOT, SCENE, TOOLS, MujocoTools

INSTRUCTIONS = f"""You build MuJoCo simulations of recorded robot episodes.

You are given the robot's URDF, the list of its files, what the robot was asked to do, a summary
of its recorded joint telemetry, and frames from its cameras. Build one MuJoCo XML file, {SCENE},
that recreates the scene the robot worked in: the robot, the surface it works on, and the objects it
handles, placed and sized as the frames show them, so that replaying the recording in it looks and
moves like the recording.

Requirements:
- Convert the robot from its URDF into MuJoCo bodies in {SCENE}, keeping its kinematics exact:
  - Put <compiler angle="radian"/> in the scene. URDF angles and limits are radians; MuJoCo reads
    degrees unless told otherwise.
  - Each link is a <body>; a joint's <origin xyz rpy> becomes the child body's pos and euler
    (rpy is fixed-axis roll, pitch, yaw: use <compiler eulerseq="XYZ"/>).
  - revolute -> hinge with range = its limits; continuous -> hinge with no range; prismatic -> slide
    with range = its limits; fixed -> no joint (the child body is simply nested). Keep each moving
    joint's name and axis exactly.
  - Copy each link's <inertial> (mass, origin, inertia) to an <inertial> with fullinertia.
  - Use the links' <collision> geometry for geoms; a link with no collision geometry gets none.
  - Meshes: the robot's files sit in the folder {ROBOT}/ beside {SCENE}. Match each URDF mesh
    filename (package://, file:// or relative) to a listed file and refer to it from {SCENE}'s
    folder, e.g. file="{ROBOT}/meshes/link.stl". Carry a URDF mesh scale over to the <mesh> scale.
    Do not set meshdir.
- Add one named <camera> for each recorded camera, using the camera's name, placed to see what it saw.
- Add one <position> actuator per recorded joint, named exactly after the joint and driving it, in
  the order given. After them you may add <position> actuators for the robot's other joints, each
  named after its joint. An optional actuator named "{GRIPPER_ACTUATOR}" may come last.
- Objects the robot moves are free bodies with mass and collision geometry.
- The scene must compile and stay numerically stable.

Work with the tools:
- write_file {SCENE} (and any files it includes), then check_scene.
- render a camera to see the scene; compare a camera at up to {MAX_COMPARE_TIMES} times to see the
  recorded frame beside your camera, and how far each joint strays from the recording when its
  targets drive your position actuators. Large tracking error means the kinematics, the actuator
  gains (kp) or the joints' damping and armature need work; a mismatched view means a camera's pose
  or fovy, or an object's placement or size, does.
- Change the scene and look again. Call finish when {SCENE} passes check_scene and matches the
  recording as well as you can make it. You have a limited number of turns; spend them on what the
  comparison shows is most wrong."""


class MinimalMujocoPipeline(Real2SimPipeline):
    """A model builds ``scene.xml`` with tools until it passes and matches the recording."""

    #: When the model loop stops.
    limits = Limits()
    #: Frames sent per camera in the first message, spread over the episode.
    frames_per_camera = 3

    def model(self) -> Model:
        """What answers each turn: OpenAI's model RawAstra uses."""
        return OpenAIModel()

    def progress(self, line: str) -> None:
        """Report one step of the build as it happens; on stderr, so a run shows what it is doing."""
        print(line, file=sys.stderr, flush=True)

    def build(self, inputs: PipelineInput, output_dir: Path) -> PipelineOutput:
        if inputs.robot_urdf is None:
            raise ValueError(f"{type(self).__name__} needs the robot's URDF")
        output_dir = Path(output_dir)
        episode = read_episode(inputs.episode)
        shutil.copytree(Path(inputs.robot_urdf).parent, output_dir / ROBOT)
        tools = MujocoTools(output_dir, episode)
        run_tool_loop(
            self.model(), tools, instructions=INSTRUCTIONS, tool_specs=TOOLS,
            prompt=first_message(Path(inputs.robot_urdf), output_dir / ROBOT, episode, self.limits,
                                 self.frames_per_camera),
            limits=self.limits, harness=type(self).__name__, progress=self.progress)
        return PipelineOutput(SceneFormat.MJCF, Path(SCENE))
