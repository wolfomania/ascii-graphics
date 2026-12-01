import numpy as np
import pygame
import pytest

from dotscape.render.codepanel import CodePanel, Metrics, Theme, highlight
from dotscape.render.compositor import (
    HANDLE_UP,
    LINES_PER_SECOND,
    MARGIN,
    STATS_UP,
    Compositor,
    FrameOptions,
    blink,
    line_at,
)
from dotscape.render.dots import DotRenderer, cell_index, dot_mask, dot_offsets
from dotscape.render.shape import Shape
from dotscape.render.tracer import LineTracer
from dotscape.scenes.base import Look, Scene

PICTURE = (320, 240)  # a StubScene at its own pitch: 64 x 48 dots, 5 pixels apart


class StubScene(Scene):
    """A flat grey canvas with a caption and a look the tests choose."""

    name = "stub"
    width, height = 64, 48
    look = Look(pitch=5.0, dither=0.9, handle="@stub")

    def __init__(self, line: str = "stub caption", seed: int = 7) -> None:
        super().__init__(seed)
        self.line = line

    def draw(self, t):
        return np.full((self.height, self.width, 3), 0.6, np.float32)

    def caption(self) -> str:
        return self.line


def changed(a: pygame.Surface, b: pygame.Surface) -> np.ndarray:
    """(height, width) mask of the pixels that differ between two frames."""
    return (Compositor.to_array(a) != Compositor.to_array(b)).any(axis=-1)


def test_dot_mask_is_round_and_bright_in_the_middle():
    k = dot_mask((6, 6), 6.0, inner=0.345, outer=0.495, gap=0.0)
    assert k[3, 3] == 1.0 and k[0, 0] == 0.0
    assert np.allclose(k, k.T) and np.allclose(k, k[::-1])


def test_dot_renderer_scales_and_leaves_gaps_dark():
    img = np.full((4, 5, 3), 0.5, np.float32)
    out = DotRenderer(cell=6, haze=0.0, bloom=0.0).render(img)
    assert out.shape == (24, 30, 3) and out.dtype == np.uint8
    assert out[3, 3, 0] > 100 and out[0, 0, 0] < 10


@pytest.mark.parametrize("cell", [1, 1.99, 0, -3])
def test_dot_renderer_rejects_tiny_cells(cell):
    with pytest.raises(ValueError, match="at least 2"):
        DotRenderer(cell=cell)


def test_dot_renderer_accepts_the_smallest_pitch_and_fractions():
    assert DotRenderer(cell=2).pitch == 2.0
    assert DotRenderer(cell=2.5).pitch == 2.5


@pytest.mark.parametrize(
    ("pitch", "inner", "outer", "gap"),
    [
        (6.0, 0.345, 0.495, 0.0),
        (720 / 135, 0.36, 0.64, 0.42),  # the lakeside look
        (2.5, 0.3, 0.5, 0.1),
        (7.3, 0.2, 0.9, 0.9),
    ],
)
def test_dot_mask_stays_between_the_gap_and_full_brightness(pitch, inner, outer, gap):
    mask = dot_mask((96, 80), pitch, inner, outer, gap)
    assert mask.shape == (80, 96) and mask.dtype == np.float32
    assert mask.min() >= gap - 1e-6
    assert mask.max() == 1.0


def test_dot_mask_without_a_gap_goes_fully_dark_between_dots():
    mask = dot_mask((60, 60), 720 / 135, inner=0.36, outer=0.64, gap=0.0)
    assert mask.min() == 0.0


def test_dot_offsets_measure_the_distance_to_the_dot_centre_in_pitches():
    offsets = dot_offsets(12, 6.0)
    assert np.allclose(offsets[:6], np.array([-5, -3, -1, 1, 3, 5]) / 12)
    assert np.allclose(offsets[:6], offsets[6:])  # the pattern repeats every pitch


def test_dot_offsets_stay_within_half_a_pitch_for_a_fractional_pitch():
    offsets = dot_offsets(720, 720 / 135)
    assert offsets.min() >= -0.5 and offsets.max() <= 0.5


def test_cell_index_maps_each_screen_pixel_to_the_cell_it_falls_in():
    assert cell_index(12, 2, 6.0).tolist() == [0] * 6 + [1] * 6
    assert cell_index(5, 2, 2.4).tolist() == [0, 0, 1, 1, 1]


@pytest.mark.parametrize(
    ("n_cells", "pitch"),
    [(135, 720 / 135), (162, 720 / 135), (120, 6.0), (10, 2.35), (7, 10 / 3), (50, 2.0)],
)
def test_cell_index_never_exceeds_the_last_cell(n_cells, pitch):
    exact = n_cells * pitch
    for n_pixels in (round(exact), round(exact) + 1, int(exact) + 9):
        index = cell_index(n_pixels, n_cells, pitch)
        assert index.min() == 0 and index.max() <= n_cells - 1
        assert (np.diff(index) >= 0).all()


def test_cell_index_keeps_showing_the_last_cell_past_the_end_of_the_canvas():
    assert cell_index(26, 10, 2.5)[-3:].tolist() == [9, 9, 9]


def test_dot_renderer_renders_a_fractional_pitch_to_whole_pixels():
    img = np.random.default_rng(0).random((162, 135, 3), dtype=np.float32)
    renderer = DotRenderer(cell=720 / 135)
    out = renderer.render(img)
    assert renderer.size_for(135, 162) == (720, 864)
    assert out.shape == (864, 720, 3) and out.dtype == np.uint8


@pytest.mark.parametrize(
    ("cell", "canvas", "size"),
    [(6, (5, 4), (30, 24)), (2.4, (3, 3), (7, 7)), (720 / 135, (135, 162), (720, 864))],
)
def test_size_for_rounds_the_scaled_canvas_to_whole_pixels(cell, canvas, size):
    assert DotRenderer(cell=cell).size_for(*canvas) == size


def test_fractional_pitch_gives_each_pixel_the_colour_of_the_cell_it_falls_in():
    red_then_blue = np.array([[[1, 0, 0], [0, 0, 1]]], np.float32)
    # gap=1 lights the whole screen, so what is left is the cell lookup alone
    out = DotRenderer(cell=2.4, haze=0.0, bloom=0.0, gap=1.0).render(red_then_blue)
    assert out.shape == (2, 5, 3)
    assert (out[:, :2] == (255, 0, 0)).all()
    assert (out[:, 2:] == (0, 0, 255)).all()


def test_whole_and_fractional_pitch_upscale_the_canvas_the_same_way():
    img = np.random.default_rng(1).random((9, 7, 3), dtype=np.float32)
    # gap=1 lights the whole screen, so only the upscaling is left to compare
    whole = DotRenderer(cell=6, haze=0.0, bloom=0.0, gap=1.0).render(img)
    nearly_whole = DotRenderer(cell=6.000001, haze=0.0, bloom=0.0, gap=1.0).render(img)
    assert whole.shape == (54, 42, 3)
    assert np.array_equal(whole, nearly_whole)


def test_gap_keeps_a_dim_floor_between_dots():
    white = np.ones((162, 135, 3), np.float32)
    renderer = DotRenderer(cell=720 / 135, haze=0.0, bloom=0.0, inner=0.36, outer=0.64, gap=0.42)
    out = renderer.render(white)
    assert out.max() == 255
    assert 105 <= out.min() <= 108  # 0.42 * 255, give or take a rounding step


def _sample(n):
    total = 0
    for i in range(n):
        total += i
    return total


def test_tracer_records_lines_and_caps_loops():
    tracer = LineTracer(__file__, max_repeats=2)
    assert tracer.run(_sample, 50) == sum(range(50))
    loop_line = _sample.__code__.co_firstlineno + 3
    assert tracer.tape.count(loop_line) == 2
    assert len(tracer.tape) < 12


def test_tracer_restores_previous_trace_function():
    import sys

    before = sys.gettrace()
    LineTracer(__file__).run(_sample, 3)
    assert sys.gettrace() is before


def test_highlight_keeps_text_and_colours_tokens():
    theme = Theme()
    lines = ["def go(x):  # hi", '    return x + 1, "s"']
    spans = highlight(lines, theme)
    assert ["".join(t for t, _ in row) for row in spans] == lines
    colours = {text.strip(): c for row in spans for text, c in row}
    assert colours["def"] == theme.keyword
    assert colours["go"] == theme.name_def
    assert colours["# hi"] == theme.comment
    assert colours['"s"'] == theme.string


def test_code_panel_layout_follows_its_metrics():
    lines = [f"x = {i}" for i in range(100)]
    metrics = Metrics(header=40, top=10, line=25, focus=3)
    panel = CodePanel("x.py", lines, (300, 300), metrics=metrics)
    assert panel.line_h == 25 and panel.body == 50
    assert panel.visible == (300 - 50) // 25
    assert panel.target(1) == 0.0
    assert panel.target(40) == pytest.approx(40 - 1 - 3)
    assert panel.target(10_000) == len(lines) - panel.visible
    assert panel.draw(40, 30.0).get_size() == (300, 300)


def test_code_panel_status_dot_blinks_inside_the_title_bar_only():
    panel = CodePanel("x.py", ["x = 1"] * 30, (300, 200))
    lit = pygame.surfarray.array3d(panel.draw(3, 30.0, blink=True))
    dark = pygame.surfarray.array3d(panel.draw(3, 30.0, blink=False))
    differs = (lit != dark).any(axis=-1)  # indexed (x, y)
    assert differs.any()
    assert not differs[:, Metrics().header :].any()


def test_code_panel_status_dot_is_lit_unless_told_otherwise():
    panel = CodePanel("x.py", ["x = 1"] * 30, (300, 200))
    default = pygame.surfarray.array3d(panel.draw(3, 30.0))
    assert np.array_equal(default, pygame.surfarray.array3d(panel.draw(3, 30.0, blink=True)))


def test_blink_is_lit_for_the_first_half_of_every_second():
    assert all(blink(t) for t in (0.0, 0.25, 0.499, 1.0, 1.1, 7.25))
    assert not any(blink(t) for t in (0.5, 0.75, 0.999, 1.5, 1.9, 7.75))


def test_line_at_walks_along_the_tape_and_wraps_around():
    tape = [10, 11, 12]
    ticks = [(k + 0.5) / LINES_PER_SECOND for k in range(7)]
    assert [line_at(tape, t) for t in ticks] == [10, 11, 12, 10, 11, 12, 10]


def test_line_at_has_nothing_to_show_for_an_empty_tape():
    assert line_at([], 3.0) is None


def test_compositor_frame_size_and_current_line(meadow):
    comp = Compositor(meadow, FrameOptions(cell=4, panel_height=200))
    surf = comp.frame(2.0)
    assert surf.get_size() == (meadow.width * 4, meadow.height * 4 + 200)
    assert comp.current_line is not None
    assert comp.panel.lines[comp.current_line - 1].strip()


def test_compositor_without_code_is_scene_only(meadow):
    comp = Compositor(meadow, FrameOptions(cell=3, show_code=False, dither=0.0))
    arr = Compositor.to_array(comp.frame(1.0))
    assert arr.shape == (meadow.height * 3, meadow.width * 3, 3)


def test_tracer_leaves_settrace_users_working():
    import sys

    seen = []

    def outer(frame, event, arg):
        if frame.f_code is _sample.__code__:
            seen.append(event)
        return outer

    sys.settrace(outer)
    try:
        LineTracer(__file__).run(_sample, 3)
    finally:
        sys.settrace(None)
    assert "line" in seen


def test_panel_scroll_does_not_depend_on_frame_history(meadow):
    fresh = Compositor(meadow, FrameOptions(cell=2, panel_height=200))
    fresh.frame(8.0)
    warmed = Compositor(meadow, FrameOptions(cell=2, panel_height=200))
    for k in range(30):
        warmed.frame(7.0 + k / 30)
    warmed.frame(8.0)
    assert fresh.panel.scroll == pytest.approx(warmed.panel.scroll)
    assert fresh.current_line == warmed.current_line


def test_frame_options_default_to_the_scenes_own_look():
    options = FrameOptions()
    assert (options.cell, options.dither, options.handle) == (None, None, None)
    assert options.shape == Shape() and options.show_code and options.panel_height == 416


def test_frame_size_follows_the_pitch_and_the_panel_height():
    # 64 x 48 dots, 4.5 pixels apart: 288 x 216
    with_code = Compositor(StubScene(), FrameOptions(cell=4.5, panel_height=100))
    without_code = Compositor(StubScene(), FrameOptions(cell=4.5, show_code=False))
    assert with_code.frame(0.0).get_size() == (288, 216 + 100) == with_code.size
    assert without_code.frame(0.0).get_size() == (288, 216) == without_code.size
    assert with_code.panel is not None and without_code.panel is None


@pytest.mark.parametrize("show_code", [True, False])
def test_lakeside_frame_is_720_pixels_wide_with_or_without_the_code_panel(lakeside, show_code):
    comp = Compositor(lakeside, FrameOptions(show_code=show_code))
    panel = FrameOptions().panel_height if show_code else 0
    assert comp.frame(2.0).get_size() == (720, 864 + panel) == comp.size


def test_unset_frame_options_fall_back_to_the_scenes_look():
    comp = Compositor(StubScene(), FrameOptions(show_code=False))
    look = StubScene.look
    assert comp.dots.pitch == look.pitch == 5.0
    assert (comp.dither, comp.handle) == (look.dither, look.handle)
    assert (comp.dots.haze, comp.dots.bloom) == (look.haze, look.bloom)
    assert comp.dots.shape == (look.inner, look.outer, look.gap)


def test_frame_options_override_the_scenes_look_even_with_falsy_values():
    comp = Compositor(StubScene(), FrameOptions(cell=3.0, dither=0.0, handle="", show_code=False))
    assert (comp.dots.pitch, comp.dither, comp.handle) == (3.0, 0.0, "")


def test_stats_line_is_the_scenes_caption():
    options = FrameOptions(show_code=False)
    first = Compositor(StubScene("first caption"), options).frame(0.0)
    again = Compositor(StubScene("first caption"), options).frame(0.0)
    second = Compositor(StubScene("second caption"), options).frame(0.0)
    rows = np.nonzero(changed(first, second).any(axis=1))[0]
    assert not changed(first, again).any()
    assert rows.size > 0
    assert rows.min() >= first.get_height() - STATS_UP - 1  # below the handle
    assert rows.max() - rows.min() < 20  # one line of text, nothing else


def test_handle_option_replaces_the_credit_above_the_stats():
    first = Compositor(StubScene(), FrameOptions(show_code=False, handle="@one")).frame(0.0)
    second = Compositor(StubScene(), FrameOptions(show_code=False, handle="@two")).frame(0.0)
    rows = np.nonzero(changed(first, second).any(axis=1))[0]
    assert rows.size > 0
    assert rows.min() >= first.get_height() - HANDLE_UP - 1
    assert rows.max() < first.get_height() - STATS_UP - 1


def test_round_shape_fills_the_corners_with_the_background_colour():
    shape = Shape("round", background=(16, 32, 48))
    frame = Compositor(StubScene(), FrameOptions(show_code=False, shape=shape)).frame(0.0)
    w, h = frame.get_size()
    corners = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]
    assert [tuple(frame.get_at(p))[:3] for p in corners] == [(16, 32, 48)] * 4


def test_round_shape_leaves_the_middle_of_the_picture_as_it_was():
    square = Compositor(StubScene(), FrameOptions(show_code=False)).frame(0.0)
    shape = Shape("round", background=(16, 32, 48))
    rounded = Compositor(StubScene(), FrameOptions(show_code=False, shape=shape)).frame(0.0)
    h, w = square.get_height(), square.get_width()
    middle = (slice(h // 2 - 20, h // 2 + 20), slice(w // 2 - 20, w // 2 + 20))
    assert np.array_equal(Compositor.to_array(square)[middle], Compositor.to_array(rounded)[middle])
    assert changed(square, rounded)[:8, :8].any()


def test_round_shape_cuts_the_picture_but_not_the_code_panel(meadow):
    shape = Shape("round", background=(16, 32, 48))
    frame = Compositor(meadow, FrameOptions(cell=3, panel_height=200, shape=shape)).frame(1.0)
    assert tuple(frame.get_at((0, 0)))[:3] == (16, 32, 48)
    assert tuple(frame.get_at((frame.get_width() - 1, frame.get_height() - 1)))[:3] != (16, 32, 48)


def test_round_shape_insets_the_captions_clear_of_the_faded_corners():
    def left_edge(shape):
        options = FrameOptions(show_code=False, shape=shape)
        a = Compositor(StubScene("first caption"), options).frame(0.0)
        b = Compositor(StubScene("second caption"), options).frame(0.0)
        return np.nonzero(changed(a, b))[1].min()

    round_shape = Shape("round")
    margin = round_shape.margin(PICTURE, MARGIN)
    assert left_edge(Shape()) >= MARGIN - 1
    assert left_edge(round_shape) >= margin - 1
    assert left_edge(round_shape) > left_edge(Shape())
