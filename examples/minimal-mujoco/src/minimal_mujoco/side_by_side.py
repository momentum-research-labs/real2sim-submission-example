"""A video of the recorded camera beside the built scene's camera, replaying the recording.

    python -m minimal_mujoco.side_by_side --scene ./simulation --episode ./episode --camera head

Writes ``<scene>/side_by_side_<camera>.mp4`` (``--out`` to choose) and opens it: the recorded video on
the left, the scene rendered from the camera of the same name on the right. ``--episode`` is a
episode directory (EPISODE.md).

The joints are driven the way the harness's ``compare`` tool drives them (:mod:`.replay`):
each recorded sample becomes the actuators' targets and physics runs between samples. A frame shows
the scene at the last sample at or before its time, which is within one sample period. The
recorded video's first frame is taken to be at the telemetry's 0 s, as ``compare`` takes it.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

from submissions.episode import read_episode
from submissions.harness.video import ffmpeg

from .tools import MujocoTools


def side_by_side(scene: Path, episode: Path, out: Path, *, camera: str, fps: float = 10.0) -> dict:
    """Write the video and return what it holds: frames, size, and the replay's tracking."""
    import mujoco

    tools = MujocoTools(Path(scene), read_episode(Path(episode)))
    if tools.recording is None:
        raise ValueError(f"{episode} has no clocked joint positions to replay")
    model = tools.load()
    width, height, video = tools.camera_size(model, camera)
    if video is None:
        raise ValueError(f"the episode has no {camera!r} video; it has {sorted(tools.episode.cameras)}")
    if camera not in [model.camera(i).name for i in range(model.ncam)]:
        raise ValueError(f"the scene has no camera {camera!r}")
    frame_bytes = width * height * 3
    recorded = subprocess.Popen(
        [ffmpeg(), "-v", "error", "-i", str(video), "-vf", f"fps={fps},scale={width}:{height}",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    writer = subprocess.Popen(
        [ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{2 * width}x{height}", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    times = tools.recording.times
    written = 0

    with mujoco.Renderer(model, height, width) as renderer:
        def on_sample(index: int, data) -> None:
            nonlocal written
            # Every frame whose time falls before the next sample shows the scene as it is now.
            until = times[index + 1] if index + 1 < len(times) else times[index] + 1e-9
            while written / fps < until:
                raw = recorded.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:   # the recorded video ended first
                    return
                renderer.update_scene(data, camera=camera)
                pair = np.hstack([np.frombuffer(raw, np.uint8).reshape(height, width, 3), renderer.render()])
                writer.stdin.write(pair.tobytes())
                written += 1

        try:
            result = tools.replay(model, on_sample=on_sample, wall_limit_s=None)
        finally:
            writer.stdin.close()
            recorded.stdout.close()
            recorded.wait()
            if writer.wait() != 0:
                raise RuntimeError(f"ffmpeg could not write {out}")
    return {"video": str(out), "frames": written, "fps": fps, "size": [2 * width, height],
            "replayed_s": result.get("replayed_s"), "unstable_at_s": result.get("unstable_at_s"),
            "against": result.get("against"), "tracking": result.get("tracking")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene", type=Path, required=True, help="the build's folder, holding scene.xml")
    parser.add_argument("--episode", type=Path, required=True, help="the real2sim episode folder")
    parser.add_argument("--camera", default="head", help="a camera both the episode and the scene have")
    parser.add_argument("--fps", type=float, default=10.0, help="frames per second of the video")
    parser.add_argument("--out", type=Path, help="default: <scene>/side_by_side_<camera>.mp4")
    parser.add_argument("--play", action=argparse.BooleanOptionalAction, default=True,
                        help="open the video when it is written (default: yes)")
    args = parser.parse_args(argv)
    scene, episode = args.scene.expanduser(), args.episode.expanduser()
    out = (args.out or scene / f"side_by_side_{args.camera}.mp4").expanduser()
    summary = side_by_side(scene, episode, out, camera=args.camera, fps=args.fps)
    worst = max((joint["max"] for joint in (summary["tracking"] or {}).values()), default=None)
    print(f"{summary['video']}: {summary['frames']} frames at {summary['fps']:g} fps, recorded left and "
          f"simulated right; replayed {summary['replayed_s']} s against {summary['against']}, largest "
          f"joint gap {worst}, unstable at {summary['unstable_at_s']}")
    if args.play:
        subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", str(out)], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
