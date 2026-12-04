"""Write frames to MP4 (through an ffmpeg pipe) or to a PNG still."""

from __future__ import annotations

import collections
import contextlib
import itertools
import multiprocessing
import os
import shutil
import signal
import subprocess
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pygame

from .render.compositor import Compositor, FrameOptions, init_pygame
from .scenes import SCENES, get_scene

MAX_WORKERS = 4  # with more, ffmpeg's encoder is the slower part and the extra ones wait
PARALLEL_FROM = 60  # frames: a shorter clip is done sooner than its workers can start up


class FFmpegMissingError(RuntimeError):
    pass


def video_size(size: tuple[int, int]) -> tuple[int, int]:
    """Exported video size: yuv420p needs even sides, so an odd last column or row is dropped."""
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


def processors() -> int:
    """The number of processors of this machine, 1 when it cannot tell."""
    return os.cpu_count() or 1


def default_workers(frames: int) -> int:
    """How many processes render a clip of ``frames`` frames: one for a short clip."""
    if frames < PARALLEL_FROM:
        return 1
    return min(MAX_WORKERS, processors())


def _can_rebuild(comp: Compositor) -> bool:
    """Whether a worker process can make this compositor again from its scene's name and seed."""
    return type(comp.scene) is SCENES.get(comp.scene.name)


_worker: Compositor | None = None  # the compositor of this process, when it is a worker


def _start_worker(scene: str, seed: int, options: FrameOptions) -> None:
    global _worker
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C reaches the parent, which stops them
    init_pygame(headless=True)
    # SDL has just made SIGTERM a quit event that nothing here reads. The pool ends the workers
    # of a broken pool with SIGTERM and waits for them, so the signal has to kill them again.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    _worker = Compositor(get_scene(scene, seed), options)


def _render_frame(t: float) -> bytes:
    assert _worker is not None
    return pygame.image.tobytes(_worker.frame(t), "RGB")


def _frame_bytes(comp: Compositor, times: Iterable[float], workers: int) -> Iterator[bytes]:
    """The frame at each of ``times`` as raw RGB bytes, in order, from ``workers`` processes.

    One worker renders in this process. More start fresh processes, which rebuild the scene.
    """
    if workers <= 1:
        for t in times:
            yield pygame.image.tobytes(comp.frame(t), "RGB")
        return
    pool = ProcessPoolExecutor(
        workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_start_worker,
        initargs=(comp.scene.name, comp.scene.seed, comp.opt),
    )
    try:
        # a short queue of frames ahead keeps every worker busy and the memory small
        ahead = iter(times)
        queue = collections.deque(
            pool.submit(_render_frame, t) for t in itertools.islice(ahead, 2 * workers)
        )
        while queue:
            frame = queue.popleft().result()
            queue.extend(pool.submit(_render_frame, t) for t in itertools.islice(ahead, 1))
            yield frame
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def render_video(
    comp: Compositor,
    path: Path,
    seconds: float,
    fps: int,
    start: float = 0.0,
    progress=None,
    workers: int | None = 1,
) -> int:
    """Render ``seconds`` of animation to ``path`` and return the number of frames.

    ``workers`` processes render the frames: 1 renders in this process and None picks by the
    length of the clip. More than one needs a registered scene. Each worker builds its own
    ``Compositor(get_scene(name, seed), comp.opt)``, so what was changed on ``comp`` or on its
    scene after they were built is missing from the frames the workers render.
    """
    frames = max(1, round(seconds * fps))
    if workers is None:
        workers = default_workers(frames) if _can_rebuild(comp) else 1
    elif workers < 1:
        raise ValueError("workers must be at least 1")
    elif workers > 1 and not _can_rebuild(comp):
        raise ValueError(
            f"{comp.scene.name!r} is not a registered scene, so workers cannot rebuild it"
        )
    times = [start + i / fps for i in range(frames)]
    # Encode to a temporary file; the target is replaced only when ffmpeg succeeds.
    tmp = path.with_name(f".{path.stem}.partial{path.suffix}")
    proc = subprocess.Popen(ffmpeg_command(tmp, comp.size, fps), stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        with contextlib.closing(_frame_bytes(comp, times, workers)) as rendered:
            for i, frame in enumerate(rendered):
                proc.stdin.write(frame)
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
