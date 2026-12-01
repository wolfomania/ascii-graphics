import dataclasses

import numpy as np
import pygame
import pytest

from dotscape.render.dots import cell_index
from dotscape.render.shape import Outline, Shape, parse_colour, rounded_alpha

CELLS = (20, 16)
PITCH = 6.0
SIZE = (120, 96)  # CELLS at PITCH
BACKGROUND = (16, 32, 48)
ROUND = Shape("round", corner=0.2, feather=8.0, background=BACKGROUND)


def noisy_surface(size: tuple[int, int] = SIZE) -> pygame.Surface:
    """A surface with a different colour at nearly every pixel, so any change shows up."""
    pixels = np.random.default_rng(3).integers(0, 256, (*size, 3), dtype=np.uint8)
    return pygame.surfarray.make_surface(pixels)


@pytest.mark.parametrize(
    ("text", "rgb"),
    [
        ("#102030", (16, 32, 48)),
        ("102030", (16, 32, 48)),
        ("abc", (170, 187, 204)),
        ("#ABC", (170, 187, 204)),
        ("  #1A2B3C ", (26, 43, 60)),
        ("black", (0, 0, 0)),
        ("White", (255, 255, 255)),
    ],
)
def test_parse_colour_accepts_hex_codes_and_black_and_white(text, rgb):
    assert parse_colour(text) == rgb


@pytest.mark.parametrize(
    "text",
    [
        "zz",
        "12345",
        "1234567",
        "",
        "   ",
        "#",
        "ggg",
        "blue",
        "-1-1-1",
        "+1+1+1",
        "10 030",
        chr(0x663) * 6,  # Arabic-Indic digits, which int() reads as numbers
    ],
)
def test_parse_colour_rejects_anything_that_is_not_a_hex_colour(text):
    with pytest.raises(ValueError, match="colour"):
        parse_colour(text)


def test_parse_colour_error_quotes_the_text_it_could_not_read():
    with pytest.raises(ValueError, match="'zz'"):
        parse_colour("zz")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"kind": "triangle"}, "shape must be"),
        ({"kind": "Round"}, "shape must be"),
        ({"kind": ""}, "shape must be"),
        ({"corner": -0.01}, "corner"),
        ({"corner": 0.51}, "corner"),
        ({"corner": 0.9}, "corner"),
        ({"corner": float("nan")}, "corner"),
        ({"feather": -1.0}, "feather"),
        ({"feather": float("nan")}, "feather"),
        ({"feather": float("inf")}, "feather"),
    ],
)
def test_shape_rejects_bad_values(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Shape(**kwargs)


@pytest.mark.parametrize(
    "kwargs", [{"kind": "round"}, {"corner": 0.0}, {"corner": 0.5}, {"feather": 0.0}]
)
def test_shape_accepts_the_edges_of_its_ranges(kwargs):
    shape = Shape(**kwargs)
    assert all(getattr(shape, name) == value for name, value in kwargs.items())


def test_shape_defaults_to_a_black_square_and_cannot_be_changed():
    shape = Shape()
    assert (shape.kind, shape.background, shape.is_round) == ("square", (0, 0, 0), False)
    assert Shape("round").is_round
    with pytest.raises(dataclasses.FrozenInstanceError):
        shape.kind = "round"


def test_round_outline_turns_everything_outside_the_outline_into_the_background():
    outline = Outline(ROUND, CELLS, PITCH)
    surf = noisy_surface()
    outline.apply(surf)
    outside = outline.alpha(SIZE) == 0.0
    pixels = pygame.surfarray.array3d(surf)  # indexed (x, y)
    w, h = SIZE
    corners = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]
    assert [tuple(surf.get_at(p))[:3] for p in corners] == [BACKGROUND] * 4
    assert outside.any()
    assert (pixels[outside.T] == BACKGROUND).all()


def test_round_outline_leaves_the_opaque_part_of_the_picture_unchanged():
    outline = Outline(ROUND, CELLS, PITCH)
    surf = noisy_surface()
    before = pygame.surfarray.array3d(surf)
    outline.apply(surf)
    after = pygame.surfarray.array3d(surf)
    opaque = (outline.alpha(SIZE) == 1.0).T  # indexed (x, y)
    assert opaque.mean() > 0.5
    assert np.array_equal(after[opaque], before[opaque])
    assert np.array_equal(after[40:80, 30:66], before[40:80, 30:66])  # the middle


def test_round_outline_fades_the_edge_between_the_picture_and_the_background():
    outline = Outline(ROUND, CELLS, PITCH)
    surf = noisy_surface()
    before = pygame.surfarray.array3d(surf).astype(int)
    outline.apply(surf)
    after = pygame.surfarray.array3d(surf).astype(int)
    alpha = outline.alpha(SIZE).T
    fading = (alpha > 0.0) & (alpha < 1.0)
    low = np.minimum(before, BACKGROUND)[fading] - 2
    high = np.maximum(before, BACKGROUND)[fading] + 2
    assert fading.any()
    assert ((after[fading] >= low) & (after[fading] <= high)).all()


def test_square_outline_does_not_touch_the_picture():
    surf = noisy_surface()
    before = pygame.surfarray.array3d(surf)
    result = Outline(Shape(), CELLS, PITCH).apply(surf)
    assert result is surf
    assert np.array_equal(pygame.surfarray.array3d(surf), before)


def test_round_outline_works_on_surfaces_of_different_sizes():
    outline = Outline(ROUND, CELLS, PITCH)
    small, large = pygame.Surface((80, 64)), pygame.Surface((120, 96))
    for surf in (small, large, small):
        surf.fill((200, 120, 40))
        outline.apply(surf)
        w, h = surf.get_size()
        assert tuple(surf.get_at((0, 0)))[:3] == BACKGROUND
        assert tuple(surf.get_at((w // 2, h // 2)))[:3] == (200, 120, 40)


@pytest.mark.parametrize("pitch", [6.0, 5.5, 720 / 135])
def test_outline_alpha_is_the_same_across_every_dot(pitch):
    size = (round(CELLS[0] * pitch), round(CELLS[1] * pitch))
    alpha = Outline(ROUND, CELLS, pitch).alpha(size)
    ix = cell_index(size[0], CELLS[0], pitch)
    iy = cell_index(size[1], CELLS[1], pitch)
    first_x = np.searchsorted(ix, np.arange(CELLS[0]))  # first pixel of each dot
    first_y = np.searchsorted(iy, np.arange(CELLS[1]))
    one_per_dot = alpha[np.ix_(first_y, first_x)]
    assert alpha.shape == (size[1], size[0])
    assert 0.0 <= alpha.min() and alpha.max() <= 1.0
    assert np.array_equal(alpha, one_per_dot[np.ix_(iy, ix)])


def test_outline_alpha_is_symmetric_for_a_whole_pixel_pitch():
    alpha = Outline(ROUND, CELLS, PITCH).alpha(SIZE)
    assert np.allclose(alpha, alpha[::-1])
    assert np.allclose(alpha, alpha[:, ::-1])


def test_rounded_alpha_rises_from_zero_to_one_along_the_corner_diagonal():
    size = (200, 100)
    shape = Shape("round", corner=0.3, feather=10.0)
    diagonal = np.arange(50, dtype=np.float32)
    alpha = rounded_alpha(diagonal, diagonal, size, shape)
    assert alpha[0] == 0.0 and alpha[-1] == 1.0
    assert (np.diff(alpha) >= 0).all()
    assert ((alpha > 0.0) & (alpha < 1.0)).any()  # a ramp, not a cut


def test_rounded_alpha_without_feather_is_a_hard_edge():
    ys, xs = np.mgrid[0:100, 0:200]
    alpha = rounded_alpha(xs + 0.5, ys + 0.5, (200, 100), Shape("round", 0.3, 0.0))
    assert np.isfinite(alpha).all()
    assert np.isin(alpha, (0.0, 1.0)).all()
    assert alpha[0, 0] == 0.0 and alpha[50, 100] == 1.0


def test_round_shape_pushes_captions_further_from_the_edges():
    size = (720, 864)
    assert Shape().margin(size, 16) == 16
    assert Shape("round").margin(size, 16) > 16
    assert Shape("round", corner=0.0, feather=0.0).margin(size, 16) == 16


@pytest.mark.parametrize(
    ("corner", "feather"),
    [(0.16, 30.0), (0.05, 40.0), (0.3, 10.0), (0.5, 40.0), (0.0, 12.0), (0.2, 0.0)],
)
def test_margin_leaves_a_caption_corner_fully_visible(corner, feather):
    size = (720, 864)
    shape = Shape("round", corner, feather)
    m = shape.margin(size, 16)
    xs = np.array([m, size[0] - m])[None, :]
    ys = np.array([m, size[1] - m])[:, None]
    assert np.allclose(rounded_alpha(xs, ys, size, shape), 1.0)
