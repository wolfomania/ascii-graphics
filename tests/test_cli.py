import os
import shutil
import subprocess

import pygame
import pytest

from dotscape import export
from dotscape.cli import build_parser, main


def test_parser_defaults_to_play():
    args = build_parser().parse_args([])
    assert args.command is None and args.scene == "lakeside"


def test_parser_leaves_the_look_to_the_scene_by_default():
    args = build_parser().parse_args([])
    assert args.cell is None and args.handle is None
    assert (args.shape, args.background) == ("square", "#000000")
    assert (args.corner, args.feather) == (0.16, 30.0)


def test_parser_reads_the_number_of_workers_of_a_render():
    args = build_parser().parse_args(["render", "x.mp4"])
    assert args.workers == 0
    assert build_parser().parse_args(["render", "x.mp4", "--workers", "3"]).workers == 3


@pytest.mark.parametrize(
    ("option", "asked"), [([], None), (["--workers", "1"], 1), (["--workers", "3"], 3)]
)
def test_render_leaves_the_number_of_workers_to_the_clip_unless_it_is_named(
    monkeypatch, tmp_path, option, asked
):
    # Arrange: a render that records the number of workers it is asked for
    seen = []

    def render_video(comp, path, seconds, fps, start, progress, workers):
        seen.append(workers)
        return 1

    monkeypatch.setattr(export, "render_video", render_video)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)

    # Act
    assert main(["render", str(tmp_path / "x.mp4"), *option]) == 0

    # Assert: no number given means None, which is the clip's length deciding
    assert seen == [asked]


def test_parser_reads_a_fractional_cell_and_the_shape_options():
    args = build_parser().parse_args(
        ["--cell", "5.5", "--shape", "round", "--background", "#102030"]
        + ["--corner", "0.2", "--feather", "12"]
    )
    assert (args.cell, args.shape, args.background) == (5.5, "round", "#102030")
    assert (args.corner, args.feather) == (0.2, 12.0)


def test_still_writes_png(tmp_path):
    out = tmp_path / "f.png"
    assert main(["--cell", "3", "still", str(out), "--t", "4"]) == 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_still_accepts_a_fractional_cell(tmp_path):
    out = tmp_path / "f.png"
    assert main(["--cell", "2.5", "still", str(out)]) == 0
    assert pygame.image.load(str(out)).get_size() == (338, 405)  # 135 x 162 dots, 2.5 px apart


def test_still_draws_lakeside_with_round_corners_in_the_background_colour(tmp_path):
    out = tmp_path / "lake.png"
    argv = ["--scene", "lakeside", "--shape", "round", "--background", "#102030"]
    assert main([*argv, "still", str(out), "--t", "3"]) == 0
    image = pygame.image.load(str(out))
    assert image.get_size() == (720, 864)
    assert tuple(image.get_at((0, 0)))[:3] == (16, 32, 48)


@pytest.mark.parametrize("cell", ["1", "1.99", "0", "-2"])
def test_cell_must_be_at_least_two(tmp_path, cell):
    with pytest.raises(SystemExit):
        main(["--cell", cell, "still", str(tmp_path / "x.png")])


def _probe(path):
    """'width,height,frames' of the first video stream, as ffprobe counts them."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames,width,height", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return probe.stdout.strip()


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="needs ffmpeg")
def test_render_writes_playable_mp4(tmp_path):
    out = tmp_path / "clip.mp4"
    assert main(["--cell", "2", "render", str(out), "--seconds", "0.5", "--fps", "10"]) == 0
    assert _probe(out) == "270,324,5"  # 135 x 162 dots, 2 px apart


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="needs ffmpeg")
def test_render_writes_a_round_lakeside_clip_at_the_scene_pitch(tmp_path):
    out = tmp_path / "lake.mp4"
    argv = ["--scene", "lakeside", "--shape", "round", "render", str(out)]
    assert main([*argv, "--seconds", "0.2", "--fps", "10"]) == 0
    assert _probe(out) == "720,864,2"


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="needs ffmpeg")
def test_render_with_worker_processes_writes_the_same_clip(tmp_path):
    # Arrange
    alone, together = tmp_path / "alone.mp4", tmp_path / "together.mp4"
    argv = ["--cell", "2", "render", "{}", "--seconds", "0.5", "--fps", "10"]

    # Act
    assert main([a.format(alone) for a in argv] + ["--workers", "1"]) == 0
    assert main([a.format(together) for a in argv] + ["--workers", "2"]) == 0

    # Assert: the same bytes, not only the same size
    assert _probe(together) == "270,324,5"
    assert together.read_bytes() == alone.read_bytes()


@pytest.mark.parametrize("bad", [["--fps", "0"], ["--seconds", "-1"], ["--workers", "-1"]])
def test_render_rejects_bad_numbers(tmp_path, bad):
    with pytest.raises(SystemExit):
        main(["render", str(tmp_path / "x.mp4"), *bad])


def test_render_rejects_more_workers_than_the_machine_has_processors(monkeypatch, tmp_path):
    monkeypatch.setattr(os, "cpu_count", lambda: 2)

    with pytest.raises(SystemExit) as exit_info:
        main(["render", str(tmp_path / "x.mp4"), "--seconds", "0.1", "--workers", "3"])

    assert "at most 2" in str(exit_info.value.code)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--background", "zz"], "colour"),
        (["--background", "12345"], "colour"),
        (["--shape", "round", "--background", "nope"], "colour"),
        (["--shape", "round", "--corner", "0.9"], "corner"),
        (["--shape", "round", "--corner", "-0.1"], "corner"),
        (["--shape", "round", "--feather", "-5"], "feather"),
    ],
)
def test_bad_shape_options_exit_with_a_message_and_write_nothing(tmp_path, options, message):
    out = tmp_path / "x.png"
    with pytest.raises(SystemExit) as exit_info:
        main([*options, "still", str(out)])
    assert message in str(exit_info.value.code)
    assert not out.exists()


def test_unknown_shape_is_rejected_by_the_parser(tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        main(["--shape", "triangle", "still", str(tmp_path / "x.png")])
    assert exit_info.value.code == 2


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_failed_export_keeps_old_file_and_leaves_no_partial(tmp_path, lakeside):
    from dotscape.export import render_video
    from dotscape.render.compositor import Compositor, FrameOptions

    out = tmp_path / "clip.mp4"
    out.write_bytes(b"previous")
    comp = Compositor(lakeside, FrameOptions(cell=2))
    real = comp.frame
    calls = []

    def flaky(t):
        calls.append(t)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(t)

    comp.frame = flaky
    with pytest.raises(KeyboardInterrupt):
        render_video(comp, out, seconds=1.0, fps=10)
    assert out.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [out]


@pytest.mark.parametrize("cell", ["nan", "inf"])
def test_cell_must_be_a_finite_number(tmp_path, cell):
    with pytest.raises(SystemExit, match="--cell"):
        main(["--cell", cell, "still", str(tmp_path / "x.png")])


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="needs ffmpeg")
def test_render_drops_the_last_column_of_an_odd_width_frame(tmp_path, capsys):
    out = tmp_path / "odd.mp4"
    argv = ["--scene", "lakeside", "--cell", "3", "render", str(out)]
    assert main([*argv, "--seconds", "0.2", "--fps", "10"]) == 0
    assert _probe(out) == "404,486,2"
    assert "404x486" in capsys.readouterr().out


def test_help_describes_when_the_render_uses_worker_processes(capsys):
    from dotscape.export import MAX_WORKERS, PARALLEL_FROM

    with pytest.raises(SystemExit):
        build_parser().parse_args(["render", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert f"0 = up to {MAX_WORKERS} for a clip of {PARALLEL_FROM} frames or more" in text


def test_help_describes_the_round_corner_options(capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "fraction of the shorter side" in text
    assert "#rrggbb, #rgb, black or white" in text
