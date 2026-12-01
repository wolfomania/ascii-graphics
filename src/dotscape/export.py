"""Write frames to MP4 (through an ffmpeg pipe) or to a PNG still."""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
from pathlib import Path

import pygame

from .render.compositor import Compositor


class FFmpegMissingError(RuntimeError):
    pass


def video_size(size: tuple[int, int]) -> tuple[int, int]:
    """Size of the exported video: yuv420p needs even sides, so an odd last column or row goes."""
    w, h = size
    return w - w % 2, h - h % 2


def ffmpeg_command(path: Path, size: tuple[int, int], fps: int, crf: int = 18) -> list[str]:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise FFmpegMissingError("ffmpeg was not found on PATH; install it to export video")
    w, h = size
    vw, vh = video_size(size)
    crop = ["-vf", f"crop={vw}:{vh}:0:0"] if (vw, vh) != (w, h) else []
    return [
        exe, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        *crop,
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path),
    ]  # fmt: skip


def render_video(
    comp: Compositor,
    path: Path,
    seconds: float,
    fps: int,
    start: float = 0.0,
    progress=None,
) -> int:
    """Render ``seconds`` of animation to ``path``. Returns the number of frames."""
    frames = max(1, round(seconds * fps))
    # encode next to the target and only move it into place once ffmpeg succeeds,
    # so a crash or Ctrl+C never leaves a truncated file that looks complete
    tmp = path.with_name(f".{path.stem}.partial{path.suffix}")
    proc = subprocess.Popen(ffmpeg_command(tmp, comp.size, fps), stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(frames):
            surf = comp.frame(start + i / fps)
            proc.stdin.write(Compositor.to_array(surf).tobytes())
            if progress:
                progress(i + 1, frames)
        proc.stdin.close()
        code = proc.wait()
    except BaseException as exc:
        proc.kill()
        with contextlib.suppress(BrokenPipeError):
            proc.stdin.close()
        proc.wait()
        tmp.unlink(missing_ok=True)
        if isinstance(exc, BrokenPipeError):
            raise RuntimeError("ffmpeg stopped accepting frames; see its error above") from exc
        raise
    if code != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg exited with status {code}")
    os.replace(tmp, path)
    return frames


def render_still(comp: Compositor, path: Path, t: float) -> None:
    pygame.image.save(comp.frame(t), str(path))
