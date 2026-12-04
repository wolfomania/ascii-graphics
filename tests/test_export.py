"""Video export: frame sizes that yuv420p can store, the ffmpeg command line and the workers."""

import multiprocessing
import os
import shutil
import subprocess
import threading
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pytest

from dotscape import export
from dotscape.export import (
    MAX_WORKERS,
    PARALLEL_FROM,
    _frame_bytes,
    default_workers,
    ffmpeg_command,
    render_video,
    video_size,
)
from dotscape.render.compositor import Compositor, FrameOptions
from dotscape.scenes.base import Look, Scene


class QuartersScene(Scene):
    """Red, green, blue and white quarters, whose dots light the whole frame."""

    name = "quarters"
    width, height = 120, 60
    look = Look(pitch=4.0, gap=1.0, haze=0.0, bloom=0.0)

    def draw(self, t):
        img = np.zeros((self.height, self.width, 3), np.float32)
        top, left = slice(0, self.height // 2), slice(0, self.width // 2)
        bottom, right = slice(self.height // 2, None), slice(self.width // 2, None)
        img[top, left], img[top, right] = (1, 0, 0), (0, 1, 0)
        img[bottom, left], img[bottom, right] = (0, 0, 1), (1, 1, 1)
        return img


@pytest.mark.parametrize(
    ("size", "even"),
    [
        ((720, 1280), (720, 1280)),
        ((405, 486), (404, 486)),
        ((404, 487), (404, 486)),
        ((7, 9), (6, 8)),
    ],
)
def test_video_size_drops_an_odd_last_column_or_row(size, even):
    assert video_size(size) == even


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_ffmpeg_command_crops_only_frames_with_an_odd_side():
    even = ffmpeg_command(Path("x.mp4"), (720, 1280), 30)
    odd = ffmpeg_command(Path("x.mp4"), (405, 486), 30)
    assert "-vf" not in even
    assert odd[odd.index("-s") + 1] == "405x486"
    assert odd[odd.index("-vf") + 1] == "crop=404:486:0:0"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_exported_video_keeps_the_colours_and_the_orientation_of_the_frame(tmp_path):
    # Arrange: a frame of four coloured quarters, 480 x 240, clear of the captions
    out = tmp_path / "quarters.mp4"
    comp = Compositor(QuartersScene(), FrameOptions(handle=""))

    # Act: export it, then read the first frame back from the file
    render_video(comp, out, seconds=0.2, fps=10)
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", str(out), "-frames:v", "1"]
        + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    ).stdout

    # Assert: every quarter keeps its colour in the middle, so no colour channel is swapped and
    # the frame is not mirrored, flipped or transposed
    width, height = comp.size
    frame = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
    middle = {
        "red": frame[height // 4, width // 4],
        "green": frame[height // 4, 3 * width // 4],
        "blue": frame[3 * height // 4, width // 4],
        "white": frame[3 * height // 4, 3 * width // 4],
    }
    on, off = 200, 60
    assert middle["red"][0] > on and middle["red"][1] < off and middle["red"][2] < off
    assert middle["green"][1] > on and middle["green"][0] < off and middle["green"][2] < off
    assert middle["blue"][2] > on and middle["blue"][0] < off and middle["blue"][1] < off
    assert (middle["white"] > on).all()


# ---- worker processes -----------------------------------------------------------------------
def test_a_short_clip_renders_in_one_process():
    assert default_workers(PARALLEL_FROM - 1) == 1


@pytest.mark.parametrize(("cpus", "workers"), [(16, MAX_WORKERS), (2, 2), (1, 1), (None, 1)])
def test_a_long_clip_gets_a_process_for_each_core_up_to_the_most_that_help(
    monkeypatch, cpus, workers
):
    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    assert default_workers(PARALLEL_FROM) == workers


def test_worker_processes_render_the_frames_of_one_process(lakeside):
    # Arrange: moments from every season
    comp = Compositor(lakeside, FrameOptions(cell=2.0))
    times = [0.0, 3.3, 7.1, 11.9, 15.2, 20.0]

    # Act
    alone = list(_frame_bytes(comp, times, workers=1))
    together = list(_frame_bytes(comp, times, workers=2))

    # Assert: the same frames, in the order of the times
    assert len(together) == len(times)
    assert together == alone


def test_a_frame_that_fails_in_a_worker_raises_and_stops_the_workers(lakeside):
    comp = Compositor(lakeside, FrameOptions(cell=2.0))

    with pytest.raises(TypeError):
        list(_frame_bytes(comp, [0.0, None, 0.2, 0.3], workers=2))

    assert multiprocessing.active_children() == []


def test_an_export_ends_when_a_worker_is_killed(lakeside):
    # Arrange: two workers that are up and rendering a long clip
    comp = Compositor(lakeside, FrameOptions(cell=2.0))
    frames = _frame_bytes(comp, [i / 30 for i in range(300)], workers=2)
    raised = []

    def drain():
        try:
            for _ in frames:
                pass
        except BaseException as exc:
            raised.append(exc)

    consumer = threading.Thread(target=drain, daemon=True)

    try:
        next(frames)  # the first frame is back, so both workers are up
        # Act: kill one, as the kernel does a process that runs out of memory
        multiprocessing.active_children()[0].kill()
        consumer.start()
        consumer.join(timeout=20)

        # Assert: the export fails, and the other worker is stopped too
        assert not consumer.is_alive(), "the export waits for a worker that does not stop"
        assert isinstance(raised[0], BrokenProcessPool)
        assert multiprocessing.active_children() == []
    finally:
        for worker in multiprocessing.active_children():
            worker.kill()  # frees a stuck export, so that the test run can end


def test_workers_cannot_rebuild_a_scene_that_is_not_registered(tmp_path):
    comp = Compositor(QuartersScene(), FrameOptions())

    with pytest.raises(ValueError, match="not a registered scene"):
        render_video(comp, tmp_path / "x.mp4", seconds=0.2, fps=10, workers=2)

    assert list(tmp_path.iterdir()) == []  # nothing was started


def test_the_number_of_workers_must_be_at_least_one(tmp_path):
    comp = Compositor(QuartersScene(), FrameOptions())

    with pytest.raises(ValueError, match="at least 1"):
        render_video(comp, tmp_path / "x.mp4", seconds=0.2, fps=10, workers=0)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_a_long_clip_of_an_unregistered_scene_renders_in_this_process(tmp_path):
    comp = Compositor(QuartersScene(), FrameOptions())

    frames = render_video(
        comp, tmp_path / "long.mp4", seconds=PARALLEL_FROM / 30, fps=30, workers=None
    )

    assert frames == PARALLEL_FROM
    assert (tmp_path / "long.mp4").stat().st_size > 0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.parametrize(
    ("registered", "frames", "ask", "workers"),
    [
        (True, PARALLEL_FROM, {}, 1),  # a caller that does not ask gets this process alone
        (True, PARALLEL_FROM, {"workers": None}, MAX_WORKERS),  # None: the clip decides
        (True, PARALLEL_FROM - 1, {"workers": None}, 1),
        (False, PARALLEL_FROM, {"workers": None}, 1),  # workers could not rebuild the scene
        (True, 5, {"workers": 3}, 3),  # a number is taken as it is
    ],
)
def test_render_video_picks_the_number_of_workers(
    monkeypatch, tmp_path, lakeside, registered, frames, ask, workers
):
    # Arrange: frames of black, so that nothing is rendered
    chosen = []

    def black_frames(comp, times, count):
        chosen.append(count)
        for _ in times:
            yield bytes(comp.size[0] * comp.size[1] * 3)

    monkeypatch.setattr(export, "_frame_bytes", black_frames)
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    comp = Compositor(lakeside if registered else QuartersScene(), FrameOptions(cell=2.0))

    # Act
    render_video(comp, tmp_path / "x.mp4", seconds=frames / 10, fps=10, **ask)

    # Assert
    assert chosen == [workers]
