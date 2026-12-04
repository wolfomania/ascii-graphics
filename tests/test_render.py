import numpy as np
import pygame
import pytest

from dotscape.draw import box_blur
from dotscape.render.compositor import (
    HANDLE_UP,
    MARGIN,
    STATS_UP,
    Compositor,
    FrameOptions,
    blink,
)
from dotscape.render.dots import DotRenderer, _to_surface, cell_index, dot_mask, dot_offsets
from dotscape.render.shape import Shape
from dotscape.scenes.base import Look, Scene

PICTURE = (320, 240)  # a StubScene at its own pitch: 64 x 48 dots, 5 pixels apart


class StubScene(Scene):
    """A flat grey canvas with a caption and a look the tests choose."""

    name = "stub"
    width, height = 64, 48
    look = Look(pitch=5.0, handle="@stub")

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


# ---- the dot renderer keeps its pixels ---------------------------------------------------
class ReferenceDotRenderer(DotRenderer):
    """The renderer as it was before it gathered straight into a surface.

    Its pixels are the contract: a faster renderer must make exactly these.
    """

    def _mask(self, size):
        if size not in self._masks:
            grey = (dot_mask(size, self.pitch, *self.shape) * 255 + 0.5).astype(np.uint8)
            rgb = np.stack([grey] * 3, axis=-1).swapaxes(0, 1)
            self._masks[size] = pygame.surfarray.make_surface(rgb)
        return self._masks[size]

    def _upscale(self, img, size):
        h, w, _ = img.shape
        if float(self.pitch).is_integer():
            return pygame.transform.scale(_to_surface(img), size)
        lo = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        big = lo[cell_index(size[1], h, self.pitch)][:, cell_index(size[0], w, self.pitch)]
        return pygame.surfarray.make_surface(big.swapaxes(0, 1))

    def render_surface(self, img):
        h, w, _ = img.shape
        size = self.size_for(w, h)
        dots = self._upscale(img, size)
        dots.blit(self._mask(size), (0, 0), special_flags=pygame.BLEND_MULT)
        if self.haze or self.bloom:
            bright = np.clip(img - 0.62, 0.0, None)
            light = box_blur(img, 1) * self.haze + box_blur(bright, 3) * (self.bloom * 2.5)
            dots.blit(
                pygame.transform.smoothscale(_to_surface(light), size),
                (0, 0),
                special_flags=pygame.BLEND_ADD,
            )
        return dots


LOOKS = [  # pitch, haze, bloom, inner, outer, gap
    (6.0, 0.16, 0.55, 0.345, 0.495, 0.0),  # the defaults, at a whole pitch
    (720 / 135, 0.0, 0.3, 0.36, 0.64, 0.42),  # the lakeside look
    (720 / 135, 0.16, 0.55, 0.36, 0.64, 0.42),
    (4.5, 0.2, 0.4, 0.3, 0.5, 0.1),
    (2.4, 0.0, 0.0, 0.345, 0.495, 0.0),  # no light between or around the dots
    (2.0, 0.1, 0.0, 0.3, 0.5, 0.0),
]


@pytest.mark.parametrize("look", LOOKS)
def test_dot_renderer_makes_the_pixels_of_the_reference_renderer(look):
    # Arrange: one renderer of each kind, fed several sizes (its caches must not leak between
    # frames) of noise that reaches past 0 and 1 on both sides
    renderer, reference = DotRenderer(*look), ReferenceDotRenderer(*look)
    rng = np.random.default_rng(5)

    for rows, columns in ((30, 20), (9, 14), (30, 20), (31, 21)):
        img = rng.random((rows, columns, 3), dtype=np.float32) * 1.3 - 0.15

        # Act, Assert
        assert np.array_equal(renderer.render(img), reference.render(img))


@pytest.mark.parametrize(
    ("canvas", "look"),
    [  # canvas (columns, rows); look (pitch, haze, bloom, inner, outer, gap)
        # For each canvas width, the smallest whole pitch at which pygame's scaler and the gather
        # of ``cell_index`` put some cell edges a pixel apart. A gap of 1 lights every screen
        # pixel with the colour of its cell, so that nothing hides the difference.
        ((4, 3), (113.0, 0.0, 0.0, 0.345, 0.495, 1.0)),
        ((8, 6), (88.0, 0.0, 0.0, 0.345, 0.495, 1.0)),
        ((12, 9), (58.0, 0.0, 0.0, 0.345, 0.495, 1.0)),
        ((53, 37), (29.0, 0.0, 0.0, 0.345, 0.495, 1.0)),
        # the lakeside's own canvas with the default look, as ``--cell 18`` draws it
        ((135, 162), (18.0, 0.16, 0.55, 0.345, 0.495, 0.0)),
    ],
)
def test_dot_renderer_scales_a_large_whole_pitch_as_the_reference_renderer_does(canvas, look):
    # Arrange
    columns, rows = canvas
    img = np.random.default_rng(columns).random((rows, columns, 3), dtype=np.float32)

    # Act
    out = DotRenderer(*look).render(img)

    # Assert
    assert np.array_equal(out, ReferenceDotRenderer(*look).render(img))


def test_dot_renderer_hands_out_a_new_surface_every_time():
    renderer = DotRenderer(cell=4.5, haze=0.0, bloom=0.0)
    first = renderer.render_surface(np.full((6, 8, 3), 0.9, np.float32))
    picture = pygame.image.tobytes(first, "RGB")

    renderer.render_surface(np.zeros((6, 8, 3), np.float32))

    assert pygame.image.tobytes(first, "RGB") == picture


def test_dot_renderer_blends_surfaces_of_one_pixel_format():
    # a blend between surfaces of different formats takes pygame's slow path
    renderer = DotRenderer(cell=720 / 135)
    dots = renderer.render_surface(np.full((9, 7, 3), 0.5, np.float32))
    assert dots.get_bitsize() == 32
    assert dots.get_masks() == renderer._mask(dots.get_size()).get_masks()


def test_blink_is_lit_for_the_first_half_of_every_second():
    assert all(blink(t) for t in (0.0, 0.25, 0.499, 1.0, 1.1, 7.25))
    assert not any(blink(t) for t in (0.5, 0.75, 0.999, 1.5, 1.9, 7.75))


def test_compositor_frame_is_the_scene_alone(lakeside):
    comp = Compositor(lakeside, FrameOptions(cell=3))
    arr = Compositor.to_array(comp.frame(1.0))
    assert arr.shape == (lakeside.height * 3, lakeside.width * 3, 3)


def test_frame_options_default_to_the_scenes_own_look():
    options = FrameOptions()
    assert (options.cell, options.handle) == (None, None)
    assert options.shape == Shape()


def test_frame_size_follows_the_pitch():
    # 64 x 48 dots, 4.5 pixels apart: 288 x 216
    comp = Compositor(StubScene(), FrameOptions(cell=4.5))
    assert comp.frame(0.0).get_size() == (288, 216) == comp.size


def test_lakeside_frame_is_720_by_864_pixels(lakeside):
    comp = Compositor(lakeside)
    assert comp.frame(2.0).get_size() == (720, 864) == comp.size


def test_unset_frame_options_fall_back_to_the_scenes_look():
    comp = Compositor(StubScene(), FrameOptions())
    look = StubScene.look
    assert comp.dots.pitch == look.pitch == 5.0
    assert comp.handle == look.handle
    assert (comp.dots.haze, comp.dots.bloom) == (look.haze, look.bloom)
    assert comp.dots.shape == (look.inner, look.outer, look.gap)


def test_frame_options_override_the_scenes_look_even_with_falsy_values():
    comp = Compositor(StubScene(), FrameOptions(cell=3.0, handle=""))
    assert (comp.dots.pitch, comp.handle) == (3.0, "")


def test_stats_line_is_the_scenes_caption():
    options = FrameOptions()
    first = Compositor(StubScene("first caption"), options).frame(0.0)
    again = Compositor(StubScene("first caption"), options).frame(0.0)
    second = Compositor(StubScene("second caption"), options).frame(0.0)
    rows = np.nonzero(changed(first, second).any(axis=1))[0]
    assert not changed(first, again).any()
    assert rows.size > 0
    assert rows.min() >= first.get_height() - STATS_UP - 1  # below the handle
    assert rows.max() - rows.min() < 20  # one line of text, nothing else


def test_handle_option_replaces_the_credit_above_the_stats():
    first = Compositor(StubScene(), FrameOptions(handle="@one")).frame(0.0)
    second = Compositor(StubScene(), FrameOptions(handle="@two")).frame(0.0)
    rows = np.nonzero(changed(first, second).any(axis=1))[0]
    assert rows.size > 0
    assert rows.min() >= first.get_height() - HANDLE_UP - 1
    assert rows.max() < first.get_height() - STATS_UP - 1


def test_round_shape_fills_the_corners_with_the_background_colour():
    shape = Shape("round", background=(16, 32, 48))
    frame = Compositor(StubScene(), FrameOptions(shape=shape)).frame(0.0)
    w, h = frame.get_size()
    corners = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]
    assert [tuple(frame.get_at(p))[:3] for p in corners] == [(16, 32, 48)] * 4


def test_round_shape_leaves_the_middle_of_the_picture_as_it_was():
    square = Compositor(StubScene(), FrameOptions()).frame(0.0)
    shape = Shape("round", background=(16, 32, 48))
    rounded = Compositor(StubScene(), FrameOptions(shape=shape)).frame(0.0)
    h, w = square.get_height(), square.get_width()
    middle = (slice(h // 2 - 20, h // 2 + 20), slice(w // 2 - 20, w // 2 + 20))
    assert np.array_equal(Compositor.to_array(square)[middle], Compositor.to_array(rounded)[middle])
    assert changed(square, rounded)[:8, :8].any()


def test_round_shape_insets_the_captions_clear_of_the_faded_corners():
    def left_edge(shape):
        options = FrameOptions(shape=shape)
        a = Compositor(StubScene("first caption"), options).frame(0.0)
        b = Compositor(StubScene("second caption"), options).frame(0.0)
        return np.nonzero(changed(a, b))[1].min()

    round_shape = Shape("round")
    margin = round_shape.margin(PICTURE, MARGIN)
    assert left_edge(Shape()) >= MARGIN - 1
    assert left_edge(round_shape) >= margin - 1
    assert left_edge(round_shape) > left_edge(Shape())
