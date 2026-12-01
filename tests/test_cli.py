import shutil
import subprocess

import pytest

from dotscape.cli import build_parser, main


def test_parser_defaults_to_play():
    args = build_parser().parse_args([])
    assert args.command is None and args.scene == "meadow"


def test_still_writes_png(tmp_path):
    out = tmp_path / "f.png"
    assert main(["--cell", "3", "still", str(out), "--t", "4"]) == 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_cell_must_be_at_least_two(tmp_path):
    with pytest.raises(SystemExit):
        main(["--cell", "1", "still", str(tmp_path / "x.png")])


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="needs ffmpeg")
def test_render_writes_playable_mp4(tmp_path):
    out = tmp_path / "clip.mp4"
    assert main(["--cell", "2", "render", str(out), "--seconds", "0.5", "--fps", "10"]) == 0
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames,width,height", "-of", "csv=p=0", str(out)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert probe.stdout.strip() == "240,704,5"


@pytest.mark.parametrize("bad", [["--fps", "0"], ["--seconds", "-1"]])
def test_render_rejects_bad_numbers(tmp_path, bad):
    with pytest.raises(SystemExit):
        main(["render", str(tmp_path / "x.mp4"), *bad])


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_failed_export_keeps_old_file_and_leaves_no_partial(tmp_path, meadow):
    from dotscape.export import render_video
    from dotscape.render.compositor import Compositor, FrameOptions

    out = tmp_path / "clip.mp4"
    out.write_bytes(b"previous")
    comp = Compositor(meadow, FrameOptions(cell=2, show_code=False))
    real = comp.frame
    calls = []

    def flaky(t, fps=None):
        calls.append(t)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(t, fps)

    comp.frame = flaky
    with pytest.raises(KeyboardInterrupt):
        render_video(comp, out, seconds=1.0, fps=10)
    assert out.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [out]
