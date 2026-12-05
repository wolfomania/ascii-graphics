"""A mother duck and her ducklings swim across the thawing lake and slip behind the trunk.

The birds are small sprites made once from soft capsules. A frame places each one by a closed
form of the second ``t``, so any second renders the same, and draws a V of ripples behind it.
"""

from __future__ import annotations

import math

import numpy as np

from ..cells import capsules, splat
from .lakeside_colour import rgb

F32 = np.float32

# fmt: off
FIRST = 21.0  # second at which the mother's centre is at START
START, STOP = -20.0, 126.0  # columns she comes in from, and where the trunk hides her
SPEED = 28.0  # columns a second
ROW = 98.0  # row of the mother's waterline
BOB = (1.2, 0.8)  # rows that a bird rises and falls, and radians a second
LAGS = (0.70, 1.06, 1.42)  # seconds that each duckling swims behind the mother
WAKE_ARMS = (14, 1.6, 0.17, 4.0)  # mother's V: ripples on an arm, columns apart, slope, gap
WAKE_SMALL = (5, 1.2, 0.2, 1.0)  # a duckling's V
REACH = (30.0, 6.0)  # columns past STOP over which the mother's V, and a duckling's, thin out
WAKE_COLOUR = rgb(226, 244, 238)
WAKE_ALPHA = 0.8  # strength of the nearest ripple of a V
BODY, HEAD, BILL, RIM = rgb(52, 42, 34), rgb(60, 46, 34), rgb(236, 176, 40), rgb(190, 160, 112)
DOWN = rgb(74, 56, 30)  # a duckling
# fmt: on


def sprite(parts, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """(colour, coverage) of a bird drawn from ``parts``, each ``(capsule points, colour,
    opacity)``, on a grid of ``width`` x ``height`` dots."""
    y, x = np.mgrid[0:height, 0:width].astype(F32)
    colour = np.zeros((height, width, 3), F32)
    cover = np.zeros((height, width), F32)
    for points, tint, opacity in parts:
        k = capsules(x, y, points) * opacity
        colour = colour * (1 - k[..., None]) + np.asarray(tint, F32) * k[..., None]
        cover = cover + (1 - cover) * k
    return colour / np.maximum(cover[..., None], 1e-4), cover


# the mother faces right; her waterline is row 6 of 9
MOTHER = sprite(
    [
        ([(4.2, 5.0, 2.0), (12.0, 5.0, 2.0)], BODY, 1.0),
        ([(2.0, 4.4, 0.7), (0.6, 3.2, 0.5)], BODY, 1.0),  # tail
        ([(12.0, 4.4, 1.0), (14.0, 2.0, 0.9)], BODY, 1.0),  # neck
        ([(14.2, 1.6, 1.3), (14.7, 1.6, 1.3)], HEAD, 1.0),
        ([(16.2, 2.2, 0.45), (17.2, 2.4, 0.4)], BILL, 1.0),
        ([(5.0, 3.2, 0.35), (12.0, 3.2, 0.35)], RIM, 0.55),  # the light along her back
    ],
    20,
    9,
)
DUCKLING = sprite(
    [
        ([(2.0, 2.0, 1.0), (3.6, 2.0, 1.0)], DOWN, 1.0),
        ([(4.6, 1.2, 0.7), (4.9, 1.2, 0.7)], DOWN, 1.0),
    ],
    7,
    4,
)


def vee(arms: tuple[int, float, float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Offsets and opacities of the ripples of a V that trails a bird that faces right."""
    n, step, slope, gap = arms
    k = np.arange(1, n + 1, dtype=F32)
    across = slope * k + 0.5
    return (
        np.concatenate([-step * k - gap] * 2),
        np.concatenate([-across, across]),
        np.concatenate([0.6 * (1 - k / (n + 1))] * 2),
    )


WAKE, WAKE_SMALLER = vee(WAKE_ARMS), vee(WAKE_SMALL)


def column(t: float) -> float:
    """Column of the mother's centre at ``t``."""
    return START + SPEED * (t - FIRST)


def row(t: float) -> float:
    """Row of a bird's waterline at ``t``: it bobs gently on the water."""
    return ROW + BOB[0] * math.sin(BOB[1] * (t - FIRST))


def blit(img: np.ndarray, bird: tuple[np.ndarray, np.ndarray], x: float, y: float) -> None:
    """Blend a sprite into ``img`` with its top left corner at (x, y), clipped to the canvas."""
    colour, cover = bird
    h, w = cover.shape
    x0, y0 = round(x), round(y)
    xs, ys = max(x0, 0), max(y0, 0)
    xe, ye = min(x0 + w, img.shape[1]), min(y0 + h, img.shape[0])
    if xs >= xe or ys >= ye:
        return
    inside = (slice(ys - y0, ye - y0), slice(xs - x0, xe - x0))
    patch = img[ys:ye, xs:xe]
    patch += (colour[inside] - patch) * cover[inside][..., None]


def ripples(img: np.ndarray, v, x: float, y: float, reach: float) -> None:
    """Draw the V ``v`` behind a bird at (x, y). Once the bird has gone behind the trunk the V
    thins out over the next ``reach`` columns, so it does not vanish at once."""
    dx, dy, alpha = v
    left = float(np.clip((STOP + reach - x) / reach, 0.0, 1.0))
    splat(img, x + dx, y + dy, WAKE_COLOUR, alpha * (WAKE_ALPHA * left))


def in_view(t: float) -> bool:
    """Whether any bird of the family, or its V, can still be seen at ``t``."""
    return column(t - LAGS[-1]) < STOP + REACH[1] and column(t) > START


def swim(img: np.ndarray, t: float) -> int:
    """Draw the family at ``t`` into ``img`` and return how many birds are on the water."""
    if not in_view(t):
        return 0
    seen = 0
    for lag in LAGS:  # the ducklings follow the mother's path, one after another
        x, y = column(t - lag), row(t - lag)
        if START < x < STOP + REACH[1]:
            ripples(img, WAKE_SMALLER, x, y + 1.2, REACH[1])
            blit(img, DUCKLING, x - 3, y - 2)
            seen += x < STOP - 5
    x, y = column(t), row(t)
    if START < x < STOP + REACH[0]:
        ripples(img, WAKE, x + 2, y + 2.0, REACH[0])
        blit(img, MOTHER, x - 10, y - 5)
        seen += x < STOP
    return seen
