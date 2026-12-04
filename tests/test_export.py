"""Video export: frame sizes that yuv420p can store, and the ffmpeg command line."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from dotscape.export import ffmpeg_command, render_video, video_size
from dotscape.render.compositor import Compositor, FrameOptions
from dotscape.scenes.base import Look, Scene


class RedScene(Scene):
    """One red canvas whose dots light the whole frame."""

    name = "red"
    width, height = 120, 60
    look = Look(pitch=4.0, gap=1.0, haze=0.0, bloom=0.0)

    def draw(self, t):
        return np.tile(np.array([1.0, 0.0, 0.0], np.float32), (self.height, self.width, 1))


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
def test_exported_video_keeps_the_colours_of_the_frame(tmp_path):
    # Arrange: a red frame, 480 x 240, whose middle is clear of the captions
    out = tmp_path / "red.mp4"
    comp = Compositor(RedScene(), FrameOptions(handle=""))

    # Act: export it, then read the first frame back from the file
    render_video(comp, out, seconds=0.2, fps=10)
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", str(out), "-frames:v", "1"]
        + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    ).stdout

    # Assert: red stays red, in the middle of the frame
    width, height = comp.size
    middle = np.frombuffer(raw, np.uint8).reshape(height, width, 3)[height // 2, width // 2]
    assert middle[0] > 200 and middle[1] < 60 and middle[2] < 60
