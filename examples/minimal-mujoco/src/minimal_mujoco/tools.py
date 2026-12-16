"""The tools the minimal harness's model builds and inspects its MuJoCo scene with.

Every tool is our own code acting on the output folder; there is no shell and no way to run code.
The model only writes files (MJCF is data), so it cannot reach ``OPENAI_API_KEY`` or anything outside
the folder, and every file a scene names is checked to be inside it before MuJoCo opens it
(:func:`submissions.contract.load_scene`).

- ``list_files``, ``read_file``, ``write_file``: the output folder
  (:class:`submissions.harness.tools.FolderTools`). The robot's copied files (``robot/``) and the
  build log are read-only.
- ``check_scene``: the structural check, as the job checks it at the end.
- ``render``: the scene from one of its cameras, after replaying the recording up to a time.
- ``compare``: the recorded camera frame beside the same camera in simulation, at a few times, and
  how closely each joint follows the recording when its targets drive the position actuators
  (:mod:`.replay`).
- ``finish``: the structural check; when it passes, the build ends with this scene.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from submissions import PipelineOutput, SceneFormat
from submissions.contract import ContractError, check_output, load_scene
from submissions.episode import Episode, joint_positions
from submissions.harness.tools import FolderTools, Images, ToolError, function_spec
from submissions.harness.video import png, rgb_frame, video_info

from .replay import MAX_REPLAY_WALL_S, ReplayError, replay

SCENE = "scene.xml"
ROBOT = "robot"
MAX_COMPARE_TIMES = 4
RENDER_WIDTH = 640

_PATH = {"type": "string", "description": "a path relative to the output folder"}
TOOLS = [
    function_spec("list_files", "List the files in the output folder.", {}),
    function_spec("read_file", "Read a text file in the output folder.", {"path": _PATH}),
    function_spec("write_file", f"Write a text file in the output folder, replacing it. {ROBOT}/ is read-only.",
                  {"path": _PATH, "text": {"type": "string"}}),
    function_spec("check_scene", f"Check {SCENE} against the MJCF contract the job checks at the end.", {}),
    function_spec("render", f"Render {SCENE} from one of its cameras after replaying the recorded joint "
                            "targets up to time_s (null: the start). Returns an image.",
                  {"camera": {"type": "string"}, "time_s": {"type": ["number", "null"]}}),
    function_spec("compare", f"Replay the whole recording through {SCENE}'s position actuators. Returns "
                             "each joint's tracking error against the recorded positions, and for each "
                             f"of up to {MAX_COMPARE_TIMES} times an image: left the recorded frame of the "
                             "camera, right the scene's camera of the same name.",
                  {"camera": {"type": "string"},
                   "times_s": {"type": "array", "items": {"type": "number"}}}),
    function_spec("finish", f"End the build with {SCENE}. It must pass check_scene.", {}),
]


class MujocoTools(FolderTools):
    """The file tools, the check, and ``render`` and ``compare`` on ``scene.xml``."""

    read_only = (ROBOT,)

    def __init__(self, output_dir: Path, episode: Episode):
        super().__init__(output_dir, episode)
        self.recording = joint_positions(episode)

    def contract_check(self) -> dict:
        return check_output(PipelineOutput(SceneFormat.MJCF, Path(SCENE)), self.output_dir,
                            joint_names=self.joint_names)

    def load(self):
        """The scene as a ``mujoco.MjModel``, its files checked to be inside the output folder."""
        try:
            return load_scene(self.output_dir / SCENE, self.output_dir)
        except ContractError as exc:
            raise ToolError(str(exc)) from exc

    def replay(self, model, until: float | None = None, on_sample=None,
               wall_limit_s: float | None = MAX_REPLAY_WALL_S) -> dict:
        """:func:`.replay.replay` of this episode's recording through ``model``."""
        try:
            return replay(model, self.joint_names, self.recording, until, on_sample, wall_limit_s)
        except ReplayError as exc:
            raise ToolError(str(exc)) from exc

    def camera_size(self, model, camera: str) -> tuple[int, int, Path | None]:
        """The size to render ``camera`` at, the recorded camera's aspect, and its video if any."""
        video = self.episode.cameras.get(camera)
        width, height = RENDER_WIDTH, RENDER_WIDTH * 3 // 4
        if video is not None:
            info = video_info(video)
            height = max(2, round(RENDER_WIDTH * info.height / info.width / 2) * 2)
        # MuJoCo's offscreen buffer bounds the render; the scene may raise it with
        # <visual><global offwidth offheight/>.
        scale = min(1.0, model.vis.global_.offwidth / width, model.vis.global_.offheight / height)
        return max(2, int(width * scale)), max(2, int(height * scale)), video

    def _render(self, model, data, camera: str, width: int, height: int) -> np.ndarray:
        import mujoco

        try:
            with mujoco.Renderer(model, height, width) as renderer:
                renderer.update_scene(data, camera=camera)
                return renderer.render()
        except ValueError as exc:  # an unknown camera
            names = [model.camera(i).name for i in range(model.ncam)]
            raise ToolError(f"{exc}; the scene's cameras are {names}") from exc

    def render(self, camera: str, time_s: float | None) -> tuple[dict, Images]:
        model = self.load()
        width, height, _ = self.camera_size(model, camera)
        replayed = self.replay(model, until=time_s or 0.0)
        pixels = self._render(model, replayed["data"], camera, width, height)
        at = replayed.get("replayed_s", 0.0)
        return ({"camera": camera, "time_s": at, "size": [width, height]},
                [(f"{camera} in simulation at {at} s", png(pixels))])

    def compare(self, camera: str, times_s: list[float]) -> tuple[dict, Images]:
        if not times_s or len(times_s) > MAX_COMPARE_TIMES:
            raise ToolError(f"give 1 to {MAX_COMPARE_TIMES} times")
        model = self.load()
        width, height, video = self.camera_size(model, camera)
        if self.recording is None:
            raise ToolError("the episode has no clocked joint positions to compare against")
        wanted = {int(np.argmin(np.abs(self.recording.times - at))): at for at in times_s}
        pictures: dict[int, np.ndarray] = {}

        def picture(index: int, data) -> None:
            if index in wanted:
                pictures[index] = self._render(model, data, camera, width, height)

        replayed = self.replay(model, on_sample=picture)
        images = []
        for index in sorted(pictures):
            at = float(self.recording.times[index])
            recorded = (rgb_frame(video, at, width, height) if video is not None
                        else np.zeros((height, width, 3), np.uint8))
            images.append((f"{camera} at {at:.2f} s: left recorded, right simulated",
                           png(np.hstack([recorded, pictures[index]]))))
        result = {key: replayed[key] for key in ("tracking", "samples", "replayed_s",
                                                  "unstable_at_s", "against")}
        if video is None:
            result["note"] = f"the episode has no recorded camera {camera!r}; the left side is blank"
        return result, images

    def run(self, name: str, arguments: dict) -> tuple[dict, Images]:
        if name == "render":
            return self.render(arguments["camera"], arguments.get("time_s"))
        if name == "compare":
            return self.compare(arguments["camera"], list(arguments["times_s"]))
        return super().run(name, arguments)
