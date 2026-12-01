import numpy as np
import pytest

from dotscape.render.codepanel import Theme, highlight
from dotscape.render.compositor import Compositor, FrameOptions
from dotscape.render.dots import DotRenderer, dot_kernel
from dotscape.render.tracer import LineTracer


def test_dot_kernel_is_round_and_bright_in_the_middle():
    k = dot_kernel(6)
    assert k[3, 3] == 1.0 and k[0, 0] == 0.0
    assert np.allclose(k, k.T) and np.allclose(k, k[::-1])


def test_dot_renderer_scales_and_leaves_gaps_dark():
    img = np.full((4, 5, 3), 0.5, np.float32)
    out = DotRenderer(cell=6, haze=0.0, bloom=0.0).render(img)
    assert out.shape == (24, 30, 3) and out.dtype == np.uint8
    assert out[3, 3, 0] > 100 and out[0, 0, 0] < 10


def test_dot_renderer_rejects_tiny_cells():
    with pytest.raises(ValueError):
        DotRenderer(cell=1)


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
