"""The light on the lake: shafts of sun, the sun's glare, its sparkles and the water's colours.

Every function here is pure and vectorised. The scene calls ``shaft_cover``, ``glare_field`` and
``sparkle_odds`` once, when it is made. For every frame it mixes the seasons (``season_mix``),
reads colour tables by row (``by_row``), flickers the glare (``flicker``) and draws the sparkles of
the moment (``sparkles``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from ..noise import hash2, value2

F32 = np.float32
Keys = Sequence[Sequence[float]]  # looping tracks, or a table of numbers per row
YEAR = 21.0  # seconds in the scene's year, as in the scene itself
VALUE_SPREAD = 0.215  # standard deviation of value2's values at steps far wider than a dot

# fmt: off
# ---- the year, as looping (second, amount) keys joined by straight lines ---------
# Each track starts at its first key and ends one year later at the same amount. The lake's
# colours, the shafts and the sun each change season at their own moments in the original.
WATER_TURN = ((5.5, 0.0), (5.9, 0.17), (6.3, 0.6), (7.3, 0.68), (7.7, 1.0), (14.0, 1.0),
              (15.0, 0.0), (26.5, 0.0))  # water: summer colours to autumn's
WATER_COLD = ((12.5, 0.0), (12.8, 0.28), (13.0, 0.49), (13.2, 0.69), (13.4, 1.0), (19.6, 1.0),
              (20.0, 0.41), (20.4, 0.27), (20.9, 0.17), (21.4, 0.0), (33.5, 0.0))  # ...to winter's
SHAFT_TURN = ((5.4, 0.0), (6.0, 0.5), (6.9, 1.0), (14.0, 1.0), (15.0, 0.0), (26.4, 0.0))
SHAFT_COLD = ((12.6, 0.0), (13.0, 0.1), (13.3, 0.5), (13.8, 1.0), (19.5, 1.0), (20.9, 0.0),
              (33.6, 0.0))

# ---- shafts of light: straight bands that widen downwards ------------------------
# where each band crosses SHAFT_ROW: left edge, its slope in columns per row, right edge, its
# slope, the row where it starts to show, and how strong it is next to the first one
SHAFT_ROW = 86
SHAFTS = ((91.72, 0.4577, 100.75, 0.5592, 36.0, 1.0),
          (56.12, 0.1371, 63.07, 0.2196, 44.0, 1.0),
          (23.3, -0.12, 28.8, -0.10, 78.0, 0.9),
          (2.2, -0.35, 8.2, -0.35, 78.0, 0.7))
SHAFT_FADE = 6.0  # rows over which a band fades in
# the light the bands add (red, green, blue out of 255) at a few rows, in each season
LIGHT_ROWS = (36, 50, 64, 78, 86, 92, 98, 104, 110, 118)
LIGHT = (((20, 19, 19), (24, 23, 23), (26, 28, 27), (28, 31, 27), (30, 28, 23), (38, 30, 24),
          (35, 30, 26), (29, 28, 25), (27, 27, 23), (25, 25, 20)),
         ((26, 17, 17), (29, 17, 17), (29, 17, 17), (26, 15, 12), (28, 24, 20), (42, 26, 17),
          (30, 31, 26), (24, 28, 22), (26, 24, 18), (19, 25, 19)),
         ((13, 13, 15), (14, 14, 15), (14, 14, 15), (12, 12, 13), (11, 11, 12), (11, 11, 12),
          (10, 11, 11), (12, 13, 14), (10, 11, 13), (9, 12, 15)))

# ---- the water, by row, in each season: (red, green, blue) out of 255 -------------
WATER_ROWS = (86, 88, 90, 92, 96, 102, 104, 106, 108, 112, 116, 119)
WATER = (((82, 124, 113), (71, 121, 106), (63, 131, 120), (60, 144, 137), (69, 151, 143),
          (64, 143, 137), (44, 128, 130), (45, 125, 128), (27, 106, 114), (21, 105, 113),
          (9, 96, 103), (9, 96, 103)),
         ((89, 110, 97), (72, 103, 87), (69, 109, 97), (57, 114, 111), (67, 134, 133),
          (53, 124, 128), (33, 108, 118), (26, 101, 113), (22, 93, 106), (15, 90, 104),
          (8, 78, 93), (8, 78, 93)),
         ((91, 103, 117), (87, 104, 121), (95, 111, 128), (100, 117, 133), (104, 119, 138),
          (83, 98, 122), (75, 89, 112), (66, 80, 105), (60, 73, 96), (44, 57, 79),
          (35, 49, 69), (35, 49, 69)))

# ---- the sun on the water: in each season the bells of the glare (see ``glare_field``) and
# how strong the glare is when ``GLARE_LEVEL`` is 1
GLARES = (((44.24, 102.04, 14.15, 6.5, 1.0), (47.86, 117.44, 22.54, 13.84, 0.4),
           (43.71, 90.83, 9.06, 7.64, 0.4), 1.21),
          ((43.68, 100.49, 12.69, 3.95, 1.0), (44.55, 117.92, 20.11, 23.57, 0.48),
           (43.01, 91.75, 8.92, 9.73, 0.52), 0.79),
          ((44.24, 102.04, 14.15, 6.5, 1.0), (47.86, 117.44, 22.54, 13.84, 0.4),
           (43.71, 90.83, 9.06, 7.64, 0.4), 1.21))
# how far the glare lifts the water towards the sun's colour at the core, through the year: more
# than 1 and the core is flat white; it swells and shrinks with the sun, mostly as the sparkles do
GLARE_LEVEL = ((0.0, 0.64), (1.0, 0.64), (1.5, 0.65), (2.0, 0.84), (2.5, 0.88), (3.0, 0.93),
               (3.5, 0.83), (4.0, 0.86), (4.5, 1.0), (5.0, 1.18), (5.5, 1.08), (6.0, 1.04),
               (6.5, 1.11), (7.0, 0.95), (7.5, 0.8), (8.0, 0.75), (8.5, 0.63), (9.0, 0.53),
               (9.5, 0.55), (10.0, 0.72), (10.5, 0.85), (11.0, 0.83), (11.5, 0.8), (12.0, 0.84),
               (12.5, 0.66), (13.0, 0.36), (13.5, 0.17), (14.0, 0.06), (15.0, 0.11), (15.5, 0.15),
               (16.0, 0.14), (16.5, 0.12), (17.0, 0.09), (17.5, 0.05), (18.0, 0.04), (18.5, 0.03),
               (19.0, 0.0), (19.5, 0.09), (20.0, 0.2), (20.5, 0.5), (20.8, 0.68), (21.0, 0.64))
GLARE_BOX = (slice(86, 120), slice(8, 88))  # rows and columns the glare can reach
GLARE_MAX = 1.3  # the glare can lift a dot past the sun's colour: the core burns out to white
# the glare flickers: broad streaks, long along the rows, a finer shimmer, and a glitter dealt
# anew with each tenth of a second; each a noise that melts from one pattern into the next
# (columns and rows per lattice step, seconds per step). STREAK_SHARE is the share of the
# streaks and shimmer's variance that is streaks, GLITTER_SHARE the share of the flicker's
# variance that is glitter, and GLARE_FLICKER how far the flicker sways the glare, as a share
STREAK_STEP = (10.0, 3.5, 0.6)
SHIMMER_STEP = (3.0, 1.5, 0.3)
GLITTER_STEP = (2.0, 1.2, 0.1)
STREAK_SHARE = 0.6
GLITTER_SHARE = 0.35
GLARE_FLICKER = 0.25
SHINES = ((214, 255, 229), (212, 255, 221), (150, 165, 185))  # the sun's colour on the water

# ---- sparkles: where they fall (peak, x, row, half width, half height, floor) -----------
# as the share of the dots in a frame, fitted to the original
SPOTS = ((0.1566, 44.6, 107.3, 21.5, 12.5, 0.0127),
         (0.1044, 45.1, 105.0, 20.3, 10.9, 0.0133),
         (0.0121, 39.3, 100.2, 11.0, 9.5, 0.0079))
SLOT = 0.1  # seconds before the sparkles are dealt again
# the most sparkles that show at once, whatever the caption counts: in the original, more of them
# than this add nothing to what is seen (they crowd where the glare already shows white)
SPARKLE_CAP = 170
# how opaque a sparkle is: from half to nearly all of the way to the glint's colour
SPARKLE_ALPHA = (0.5, 0.95)
# fmt: on


def track(t: float, keys: Keys) -> float:
    """A looping track drawn with straight lines between (second, amount) keys.

    The keys run from a first moment to one year later, where the amount must be the same again.
    """
    t %= YEAR
    if t < keys[0][0]:
        t += YEAR
    seconds, amounts = zip(*keys, strict=True)
    return float(np.interp(t, seconds, amounts))


def season_mix(t: float, turn: Keys, cold: Keys) -> np.ndarray:
    """Shares of summer, autumn and winter at ``t`` (they add up to 1), as float32."""
    chill = track(t, cold)
    autumn = track(t, turn) * (1.0 - chill)
    return np.array([1.0 - autumn - chill, autumn, chill], F32)


def by_row(
    rows: Sequence[float],
    tables: Sequence[Sequence[Sequence[float]]],
    at: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Colours of a table at the given rows, for each season: shape (seasons, len(at), 3).

    ``tables`` holds one (red, green, blue) triple out of 255 for every row in ``rows``, for each
    season; the colours in between are joined by straight lines and come out in [0, 1].
    """
    seasons = np.asarray(tables, F32) / 255
    out = np.empty((len(seasons), len(at), 3), F32)
    for s, table in enumerate(seasons):
        for c in range(3):
            out[s, :, c] = np.interp(at, rows, table[:, c])
    return out


def shaft_cover(x: np.ndarray, y: np.ndarray, shafts: Keys = SHAFTS) -> np.ndarray:
    """How much of every dot the bands of light cover, as float32 in [0, 1].

    A band has straight edges and a soft rim of one dot (a dot on an edge is half covered); it
    fades in over ``SHAFT_FADE`` rows from where it starts. Where bands meet, the stronger one
    counts.
    """
    out = np.zeros(x.shape, F32)
    row = y - SHAFT_ROW
    for left, left_slope, right, right_slope, top, weight in shafts:
        lo, hi = left + left_slope * row, right + right_slope * row
        inside = np.clip(np.minimum(x - lo, hi - x) + 0.5, 0.0, 1.0)
        start = np.clip((y - top) / SHAFT_FADE, 0.0, 1.0)
        out = np.maximum(out, weight * inside * start).astype(F32)
    return out


def glare_field(
    x: np.ndarray,
    y: np.ndarray,
    core: Sequence[float],
    halo: Sequence[float],
    column: Sequence[float],
) -> np.ndarray:
    """The sun's reflection before it is scaled, as float32.

    Three bells, each given as (x, row, half width, half height, share of the core's strength):
    the core itself, a wide faint halo, and a tall narrow column that reaches up to the far shore.
    """
    out = np.zeros(x.shape, F32)
    for cx, cy, rx, ry, share in (core, halo, column):
        out += share * np.exp(-(((x - cx) / rx) ** 2) - ((y - cy) / ry) ** 2)
    return out


def drift(
    x: np.ndarray,
    y: np.ndarray,
    t: float,
    seed: int,
    step: Sequence[float],
    cache: dict | None = None,
) -> np.ndarray:
    """Noise with unit spread that melts from one pattern into the next as time passes.

    ``step`` gives the columns and rows of the noise's lattice and the seconds that a pattern
    lasts. The year holds a whole number of patterns, so the noise joins up at the loop. A pattern
    is the same whenever it is asked for, so a ``cache`` (a dict kept by the caller for one fixed
    ``x`` and ``y``) can hold the patterns already made; it never changes the result.
    """
    patterns = round(YEAR / step[2])
    cycle = (t % YEAR) / step[2]
    first = int(cycle)
    ease = cycle - first
    ease = ease * ease * (3.0 - 2.0 * ease)

    def pattern(k: int) -> np.ndarray:
        k %= patterns
        if cache is not None and (seed, step, k) in cache:
            return cache[(seed, step, k)]
        field = value2(x / step[0] + 37.1 * k, y / step[1] + 11.7 * k, seed)
        if cache is not None:
            cache[(seed, step, k)] = field
        return field

    # the blend of two patterns is calmer than either: bring its spread back to that of one
    blend = (1.0 - ease) * pattern(first) + ease * pattern(first + 1)
    return ((blend - 0.5) / (VALUE_SPREAD * math.hypot(1.0 - ease, ease))).astype(F32)


def flicker(
    x: np.ndarray, y: np.ndarray, t: float, seed: int, cache: dict | None = None
) -> np.ndarray:
    """Flicker for the glare with unit spread, as float32: broad streaks, a finer shimmer and a
    glitter that changes with every tenth of a second."""
    streaks = drift(x, y, t, seed, STREAK_STEP, cache)
    shimmer = drift(x, y, t, seed + 1, SHIMMER_STEP, cache)
    glitter = drift(x, y, t, seed + 2, GLITTER_STEP, cache)
    mixed = math.sqrt(STREAK_SHARE) * streaks + math.sqrt(1.0 - STREAK_SHARE) * shimmer
    return (math.sqrt(1.0 - GLITTER_SHARE) * mixed + math.sqrt(GLITTER_SHARE) * glitter).astype(F32)


def sparkle_odds(x: np.ndarray, y: np.ndarray, spots: Keys = SPOTS) -> np.ndarray:
    """Odds that a sparkle falls on or before each dot of a list, for each season.

    ``x`` and ``y`` list the dots of water. Each season has its own share per dot: a bell
    around the glare and a floor all over; the odds are running totals ending at 1, float64.
    """
    odds = np.empty((len(spots), len(x)))
    for s, (peak, cx, cy, rx, ry, floor) in enumerate(spots):
        share = floor + peak * np.exp(-(((x - cx) / rx) ** 2) - ((y - cy) / ry) ** 2)
        odds[s] = np.cumsum(share) / share.sum()
    odds[:, -1] = 1.0
    return odds


def slot_of(t: float) -> int:
    """The number of the pattern of sparkles showing at ``t``; the year holds a whole number."""
    return int(((t % YEAR) + 1e-6) / SLOT)


def sparkles(
    odds: np.ndarray, mix: np.ndarray, t: float, count: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Where ``count`` sparkles fall at ``t`` (indices into the list of water dots) and how opaque.

    Every ``SLOT`` seconds the sparkles are dealt anew from the odds of the seasons in ``mix``.
    """
    k = np.arange(count)
    slot = np.full(count, slot_of(t))
    where = hash2(k, slot, seed)
    which = np.searchsorted(np.cumsum(mix), hash2(k, slot, seed + 1))
    which = np.minimum(which, len(mix) - 1)
    pick = np.empty(count, np.intp)
    for s in range(len(mix)):
        mine = which == s
        pick[mine] = np.searchsorted(odds[s], where[mine])
    pick = np.minimum(pick, odds.shape[1] - 1)
    faint, bright = SPARKLE_ALPHA
    return pick, (faint + (bright - faint) * hash2(k, slot, seed + 2)).astype(F32)
