"""Video export: frame sizes that yuv420p can store, and the ffmpeg command line."""

import shutil
from pathlib import Path

import pytest

from dotscape.export import ffmpeg_command, video_size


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
