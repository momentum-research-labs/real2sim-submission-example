"""Camera frames from an episode's videos with ffmpeg, and PNG images from pixels.

The ffmpeg binary is the one the ``imageio-ffmpeg`` wheel carries when it is installed (as in a
packaged submission, whose base image has no ffmpeg), else the system's. No ``ffprobe``: what a video
is comes from what ``ffmpeg -i`` prints.
"""
from __future__ import annotations

import re
import struct
import subprocess
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def ffmpeg() -> str:
    try:
        import imageio_ffmpeg
    except ImportError:
        return "ffmpeg"
    return imageio_ffmpeg.get_ffmpeg_exe()


def video_duration(ffmpeg_info: str) -> float:
    """The duration ffmpeg prints for its input (``Duration: 00:01:02.50``), in seconds."""
    found = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", ffmpeg_info)
    if not found:
        raise ValueError("ffmpeg reported no duration for the video")
    hours, minutes, seconds = found.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def video_size(ffmpeg_info: str) -> tuple[int, int]:
    """The width and height ffmpeg prints for its input's video stream."""
    found = re.search(r"Video:.*?\b(\d{2,5})x(\d{2,5})\b", ffmpeg_info)
    if not found:
        raise ValueError("ffmpeg reported no video size")
    return int(found.group(1)), int(found.group(2))


@dataclass(frozen=True)
class VideoInfo:
    duration_s: float
    width: int
    height: int


def video_info(video: Path) -> VideoInfo:
    # Without an output ffmpeg describes its input on stderr and exits non-zero; only the
    # description is wanted.
    info = subprocess.run([ffmpeg(), "-hide_banner", "-i", str(video)],
                          capture_output=True, text=True, timeout=60).stderr
    return VideoInfo(video_duration(info), *video_size(info))


def _frame(video: Path, at: float, output: list[str]) -> bytes:
    # Converted to full-range colour first: ffmpeg 9 refuses to JPEG-encode limited range.
    frame = subprocess.run(
        [ffmpeg(), "-v", "error", "-ss", f"{at:.3f}", "-i", str(video), "-frames:v", "1", *output, "-"],
        capture_output=True, check=True, timeout=120).stdout
    if not frame:
        raise ValueError(f"{video.name}: no frame at {at:.2f}s")
    return frame


def jpeg_frames(video: Path, count: int) -> list[bytes]:
    """``count`` JPEG frames spread over ``video``: the middle of each of ``count`` equal slices,
    never past the last frame however short the video."""
    if count <= 0:
        return []
    duration = video_info(video).duration_s
    return [_frame(video, duration * (index + 0.5) / count,
                   ["-vf", "scale=640:-2,format=yuvj420p", "-f", "image2pipe", "-c:v", "mjpeg"])
            for index in range(count)]


def rgb_frame(video: Path, at: float, width: int, height: int) -> np.ndarray:
    """The frame at ``at`` seconds, scaled to ``width`` x ``height``, as an (height, width, 3) array."""
    raw = _frame(video, at, ["-vf", f"scale={width}:{height}", "-f", "rawvideo", "-pix_fmt", "rgb24"])
    return np.frombuffer(raw, dtype=np.uint8)[:height * width * 3].reshape(height, width, 3)


def png(pixels: np.ndarray) -> bytes:
    """An (height, width, 3) uint8 array as PNG bytes."""
    height, width, _ = pixels.shape
    rows = b"".join(b"\0" + row.tobytes() for row in np.ascontiguousarray(pixels, dtype=np.uint8))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b""))
