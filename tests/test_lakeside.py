"""The lakeside scene: frame format, a pure and looping year, and the caption numbers.

Pixel colours are deliberately not checked: the picture is still being tuned.
"""

import math
import re

import numpy as np
import pytest

from dotscape.draw import box_blur
from dotscape.scenes import SCENES
from dotscape.scenes.lakeside import (
    ALOFT,
    CHILL,
    CROWN_DETAIL,
    CROWN_FALL,
    FOLIAGE,
    GAPS,
    GLINTS,
    LEAF_DROP,
    LEAF_RETURN,
    LOOP,
    RIPEN,
    ROPES,
    SEAT,
    TEXTURE,
    TICK,
    YOUNG,
    Lakeside,
    curve,
    leaf_turn,
    season_of,
    swing_angle,
)
from dotscape.scenes.lakeside_maps import CROWN_LIGHT, LEAVES_FALL, LEAVES_RETURN, letters
from dotscape.scenes.lakeside_spring_sap import SAP, sap_time
from dotscape.scenes.lakeside_spring_score import warp
from dotscape.scenes.lakeside_time import settle

# a moment in each season, in the thaw and at the end of the year
YEAR = [0.5, 3.5, 6.5, 9.5, 12.5, 14.5, 17.5, 20.5, 22.5, 24.5, 26.5, 27.9]
LEAFY = re.compile(
    r"(?P<season>summer|autumn) +sparkles +(?P<sparkles>\d+) +leaves +(?P<count>\d+)"
    r" +swing (?P<swing>[+-]\d+\.\d)°"
)
WINTER = re.compile(
    r"(?P<season>winter) +sparkles +(?P<sparkles>\d+) +flakes +(?P<count>\d+)"
    r" +swing (?P<swing>[+-]\d+\.\d)°"
)


def test_lakeside_is_registered_with_a_135_by_162_canvas_and_a_28_second_year(lakeside):
    assert SCENES["lakeside"] is Lakeside
    assert (lakeside.width, lakeside.height) == (135, 162)
    assert lakeside.loop == LOOP == 28.0


@pytest.mark.parametrize("t", YEAR)
def test_draw_returns_a_finite_rgb_canvas_in_range(lakeside, t):
    img = lakeside.draw(t)
    assert img.shape == (162, 135, 3)
    assert np.isfinite(img).all()
    assert img.min() >= 0.0 and img.max() <= 1.0


@pytest.mark.parametrize("t", YEAR)
def test_draw_returns_float32_all_year_round(lakeside, t):
    img = lakeside.draw(t)
    assert img.dtype == np.float32, f"draw({t}) returned {img.dtype}"


def test_the_dot_texture_shifts_dark_and_bright_dots_alike(lakeside):
    # the 2x2 pattern adds a fixed light to each dot, not a share of its colour
    dark = lakeside.textured(np.full((162, 135, 3), 0.2, np.float32)) - 0.2
    bright = lakeside.textured(np.full((162, 135, 3), 0.8, np.float32)) - 0.8
    assert np.allclose(dark, bright, atol=1e-6)
    assert np.allclose(dark[:2, :2, 0] * 255, TEXTURE, atol=1e-3)
    assert np.allclose(dark[..., 0], dark[..., 2])  # every channel alike
    assert abs(dark.mean()) * 255 < 0.05  # the picture as a whole is no lighter or darker


def test_draw_gives_the_same_frame_for_the_same_time(lakeside):
    assert np.array_equal(lakeside.draw(5.0), lakeside.draw(5.0))


def test_draw_does_not_depend_on_which_frames_came_before(lakeside):
    first = lakeside.draw(3.0)
    first_caption = lakeside.caption()
    lakeside.draw(8.0)
    again = lakeside.draw(3.0)
    assert np.array_equal(first, again)
    assert lakeside.caption() == first_caption


def test_scenes_with_the_same_seed_draw_the_same_frame_whatever_they_drew_before():
    used, fresh = Lakeside(), Lakeside()
    used.draw(8.0)
    assert np.array_equal(used.draw(3.0), fresh.draw(3.0))


@pytest.mark.parametrize(
    "t", [0.25, 3.25, 8.75, 11.25, 14.75, 17.25, 20.75, 21.25, 23.5, 25.75, 27.75]
)
def test_the_year_repeats_exactly_after_28_seconds(lakeside, t):
    # these times are exact in binary, so t and t + 28 reduce to the same moment
    now = lakeside.draw(t)
    stats_now = dict(lakeside.stats)
    a_year_on = lakeside.draw(t + LOOP)
    assert np.array_equal(now, a_year_on)
    assert lakeside.stats == stats_now


@pytest.mark.parametrize("t", [1.0, 2.5, 5.0, 5.5, 26.0, 27.0])
def test_the_butterfly_beats_its_wings_the_same_way_every_year(lakeside, t):
    # video frames land on these times, while the butterfly is in the air
    assert np.array_equal(lakeside.draw(t), lakeside.draw(t + LOOP))


@pytest.mark.parametrize(
    "t", [0.07, 3.37, 8.83, 11.77, 16.21, 19.57, 20.93, 22.31, 24.77, 26.43, 27.91]
)
def test_the_year_repeats_to_within_rounding_for_any_time(lakeside, t):
    now, a_year_on = lakeside.draw(t), lakeside.draw(t + LOOP)
    assert np.abs(now - a_year_on).max() < 1e-4


@pytest.mark.parametrize(
    ("t", "season"),
    [(0.5, "summer"), (6.0, "autumn"), (13.0, "winter"), (20.0, "spring"), (27.0, "summer")],
)
def test_season_label_follows_the_year(lakeside, t, season):
    lakeside.draw(t)
    assert season_of(t) == season
    assert lakeside.stats["season"] == season


@pytest.mark.parametrize("t", [0.0, 5.9, 6.0, 12.9, 13.0, 19.99, 20.0, 26.99, 27.0])
def test_season_label_repeats_every_year(t):
    assert season_of(t) == season_of(t + LOOP) == season_of(t - LOOP)


@pytest.mark.parametrize("t", [0.0, 0.7, 1.05, 2.1, 3.3, 12.34, 18.9, 19.0])
def test_swing_angle_follows_a_sine_that_peaks_at_3_7_degrees_every_4_2_seconds(t):
    assert swing_angle(t) == pytest.approx(3.7 * math.sin(2 * math.pi * t / 4.2), abs=1e-9)


@pytest.mark.parametrize("t", [20.9, 25.0, 27.5])
def test_after_the_thaw_the_swing_is_nudged_by_the_third_of_a_swing_the_year_lacks(t):
    # 28 s hold 6 2/3 swings of 4.2 s: the phase gains the missing third, eased in from 19 s on
    lacking = 7 - LOOP / 4.2
    nudged = 3.7 * math.sin(2 * math.pi * (t / 4.2 + lacking * settle(t)))
    assert swing_angle(t) == pytest.approx(nudged, abs=1e-9)
    assert abs(swing_angle(t)) <= 3.7


def test_the_swing_makes_seven_whole_swings_in_the_year_and_joins_up():
    angles = np.array([swing_angle(t) for t in np.linspace(0.0, LOOP, 5600, endpoint=False)])
    assert np.count_nonzero((angles[:-1] <= 0) & (angles[1:] > 0)) == 7  # seven rises through rest
    assert swing_angle(LOOP - 1e-9) == pytest.approx(swing_angle(0.0), abs=1e-6)


def test_swing_angle_stays_within_its_peak_and_repeats_every_year():
    angles = [swing_angle(t) for t in np.linspace(0.0, LOOP, 400)]
    assert max(abs(a) for a in angles) <= 3.7 + 1e-9
    assert swing_angle(1.05) == pytest.approx(3.7)
    assert swing_angle(3.3 + LOOP) == pytest.approx(swing_angle(3.3))


@pytest.mark.parametrize("t", [0.5, 8.0, 16.0])
def test_stats_report_the_swing_angle_of_the_frame(lakeside, t):
    lakeside.draw(t)
    assert lakeside.stats["swing"] == pytest.approx(swing_angle(t))


@pytest.mark.parametrize("t", [0.5, 8.0])
def test_caption_of_a_leafy_frame_lists_sparkles_leaves_and_swing(lakeside, t):
    lakeside.draw(t)
    caption = lakeside.caption()
    match = LEAFY.fullmatch(caption)
    assert match, caption
    assert match["season"] == lakeside.stats["season"]
    assert int(match["sparkles"]) == lakeside.stats["sparkles"]
    assert int(match["count"]) == lakeside.stats["leaves"]
    assert float(match["swing"]) == pytest.approx(lakeside.stats["swing"], abs=0.05)


@pytest.mark.parametrize("t", [13.5, 16.0, 19.0])
def test_caption_of_a_winter_frame_lists_sparkles_flakes_and_swing(lakeside, t):
    lakeside.draw(t)
    caption = lakeside.caption()
    match = WINTER.fullmatch(caption)
    assert match, caption
    assert int(match["sparkles"]) == lakeside.stats["sparkles"]
    assert int(match["count"]) == lakeside.stats["flakes"]
    assert float(match["swing"]) == pytest.approx(lakeside.stats["swing"], abs=0.05)


@pytest.mark.parametrize(("t", "leaves"), [(8.0, 25), (11.0, 63), (20.4, 0)])
def test_leaves_in_the_air_follow_the_aloft_track(lakeside, t, leaves):
    lakeside.draw(t)
    assert lakeside.stats["leaves"] == math.floor(curve(t, ALOFT) + 0.5) == leaves


@pytest.mark.parametrize("t", [8.3, 10.6, 12.2])
def test_leaves_in_the_air_round_the_track_to_the_nearest_leaf(lakeside, t):
    # between keyframes the track is a fraction of a leaf; at these times about .6
    lakeside.draw(t)
    assert lakeside.stats["leaves"] == math.floor(curve(t, ALOFT) + 0.5)


@pytest.mark.parametrize("t", [13.5, 16.0, 19.0])
def test_winter_flurry_keeps_around_75_flakes_in_view(lakeside, t):
    lakeside.draw(t)
    assert 65 <= lakeside.stats["flakes"] <= 85


@pytest.mark.parametrize("t", [0.5, 3.0, 9.0])
def test_no_snow_falls_before_winter(lakeside, t):
    lakeside.draw(t)
    assert lakeside.stats["flakes"] == 0


@pytest.mark.parametrize("t", [14.5, 15.0, 15.2])
def test_the_last_leaves_of_autumn_stay_brown_until_they_fall(t):
    foliage = float(curve(t, FOLIAGE))
    assert foliage > 0.0
    assert leaf_turn(t, foliage) == 1.0


@pytest.mark.parametrize("t", [19.6, 20.0, 20.95, 24.5, 26.0, 27.5])
def test_the_leaves_come_back_green_in_spring(t):
    assert leaf_turn(t, float(curve(t, FOLIAGE))) == 0.0


LUMA = np.array([0.299, 0.587, 0.114], np.float32)


@pytest.mark.parametrize("t", [1.05, 3.15])  # the swing at either end of its arc
def test_the_seat_casts_a_three_row_shadow_that_follows_it(lakeside, t):
    reach = SEAT[1] - (ROPES[0][1] + ROPES[1][1]) / 2
    cx = int(SEAT[0] + reach * math.sin(math.radians(swing_angle(t))))
    lum = lakeside.draw(t) @ LUMA
    band = lum[126:129].mean(0) / np.concatenate([lum[124:126], lum[129:131]]).mean(0)
    under = band[cx - 6 : cx + 3]
    beside = np.r_[band[cx - 16 : cx - 12], band[cx + 13 : cx + 17]]
    assert np.median(under) < 0.7
    # beside the seat only the meadow's own dappling: the target is 0.86 at 3.15 s
    assert np.median(beside) > 0.8


def crown_detail(lakeside, t):
    """The light on the crown's plain leaves, away from the sky holes, less a 7-dot blur."""
    area = np.zeros(lakeside.crown.shape, bool)
    area[5:37, 6:105] = True
    leafy = area & lakeside.crown & (box_blur(lakeside.opening, 2) < 0.02)
    lum = lakeside.draw(t) @ LUMA
    return (lum - box_blur(lum, 3))[leafy]


def test_the_crowns_leaves_shift_in_the_light_over_seconds(lakeside):
    # Act: how alike the crown's detail stays after a tenth of a second and after two seconds
    starts = (0.5, 2.0, 3.5)
    soon = [
        np.corrcoef(crown_detail(lakeside, t), crown_detail(lakeside, t + 0.1))[0, 1]
        for t in starts
    ]
    later = [
        np.corrcoef(crown_detail(lakeside, t), crown_detail(lakeside, t + 2.0))[0, 1]
        for t in starts
    ]

    # Assert: the targets are 0.89 and 0.53; a crown that only flickers about one fixed light
    # stays at 0.79 after two seconds
    assert np.mean(soon) > 0.84
    assert np.mean(later) < 0.65


def test_the_autumn_crown_holds_its_pattern_for_half_a_second(lakeside):
    # Act: how alike the crown's detail stays after half a second, from four moments
    starts = (8.0, 8.8, 9.6, 10.4)
    kept = [
        np.corrcoef(crown_detail(lakeside, t), crown_detail(lakeside, t + 0.5))[0, 1]
        for t in starts
    ]

    # Assert: the target is 0.65, on average from the same moments
    assert np.mean(kept) > 0.64


def rope_columns(img, row, lo, hi):
    """The columns between ``lo`` and ``hi`` where a rope shows on ``row``: warm dots far paler
    than the water and hills behind them (a glint on the water is pale but blue)."""
    r, _, b = img[row, lo:hi].T
    lum = img[row, lo:hi] @ LUMA
    return [lo + k for k in np.nonzero((lum > np.median(lum) + 0.12) & (r > b + 0.06))[0]]


@pytest.mark.parametrize("row", [50, 75, 100])
def test_at_rest_the_ropes_hang_one_dot_wide_straight_down_from_their_knots(lakeside, row):
    img = lakeside.draw(0.0)  # the swing passes through rest at the start of the loop
    assert rope_columns(img, row, 60, 80) == [70]
    assert rope_columns(img, row, 84, 100) == [92]


def test_the_ropes_swing_about_their_knots(lakeside):
    # at the far end of the swing the left rope crosses row 61 at column 72 and row
    # 91 at column 74, and the right rope row 61 at column 93 (rows off the darker twists); read
    # one 4.2 s swing later than 1.0 s, when the rainbow no longer lies across those rows
    img = lakeside.draw(5.2)
    assert rope_columns(img, 61, 60, 80) == [72]
    assert rope_columns(img, 91, 60, 80) == [74]
    assert rope_columns(img, 61, 84, 100) == [93]


@pytest.mark.parametrize("knot", [0, 1])
def test_each_rope_forks_into_two_legs_just_above_the_seat(lakeside, knot):
    # Arrange: at rest the seat's top row is 112 and each rope hangs straight down its column;
    # the rope is warm, the water and its glints cool
    img = lakeside.draw(0.0)
    warm = img[..., 0] - img[..., 2]
    rope = int(ROPES[knot][0])

    # Assert: a single strand down to row 107, then two legs either side of it for three rows
    assert warm[105, rope] > max(warm[105, rope - 1], warm[105, rope + 1])
    for row in (109, 110, 111):
        assert min(warm[row, rope - 1], warm[row, rope + 1]) > warm[row, rope] + 0.04


def test_every_third_row_of_a_rope_is_a_darker_twist(lakeside):
    lum = lakeside.draw(0.0) @ LUMA
    rows = np.arange(45, 100)
    rope = lum[rows, 70]
    twist = rows % 3 == 0
    assert rope[twist].mean() < 0.86 * rope[~twist].mean()


def seat_rows(lakeside, t):
    """The mean colour (0-255) of the middle of the seat's snow cap and three rows at ``t``."""
    reach = SEAT[1] - (ROPES[0][1] + ROPES[1][1]) / 2
    angle = math.radians(swing_angle(t))
    cx = SEAT[0] + reach * math.sin(angle)
    cy = round(SEAT[1] - reach * (1 - math.cos(angle)))
    cols = np.arange(round(cx - 7), round(cx + 8))
    img = lakeside.draw(t) * 255
    return [img[cy + d, cols].mean(axis=0) for d in (-1, 0, 1, 2)]


def test_the_seat_is_frosted_pale_under_its_snow_in_winter(lakeside):
    # Act
    cap, top, face, under = seat_rows(lakeside, 17.0)

    # Assert: measured (202, 208, 219), (195, 196, 204), (137, 128, 117) and (87, 81, 77)
    assert cap @ LUMA < 225
    assert top @ LUMA > 180 and top[2] > top[0]
    assert face @ LUMA > 120 and under @ LUMA > 75


def test_the_seats_face_and_underside_are_warm_brown_wood_in_summer(lakeside):
    # Act
    _, top, face, under = seat_rows(lakeside, 3.0)

    # Assert: measured (182, 176, 135), (124, 117, 80) and (75, 69, 52)
    assert face[0] - face[2] > 35
    assert under[0] - under[2] > 15


def test_the_bank_by_the_water_lies_in_the_sun_beyond_the_trees_shade(lakeside):
    lum = lakeside.draw(3.3) @ LUMA
    assert lum[116:119, 102:110].mean() > 2.5 * lum[122:126, 102:110].mean()


def test_the_sunny_patch_by_the_trunk_is_crossed_by_branch_shadows(lakeside):
    # Arrange
    lum = lakeside.draw(3.3) @ LUMA

    # Act: its bright upper lobe, and the striped stretch below it
    lobe, striped = lum[136:144, 112:128].mean(), lum[147:157, 100:118].mean()

    # Assert: the target is 0.70; a plain patch of sun gives 1.15
    assert striped / lobe < 0.85


def leaf_roughness(img):
    """Mean brightness step between side-by-side orange leaf dots high in the crown."""
    part = img[2:34, 2:108]
    leaf = part[..., 0] > part[..., 1] + 0.06
    pairs = leaf[:, 1:] & leaf[:, :-1]
    return np.abs(np.diff(part @ LUMA, axis=1))[pairs].mean()


@pytest.mark.parametrize("t", [10.5, 12.5])
def test_the_crowns_leaves_speckle_as_they_wither(lakeside, t):
    # targets: 17.6 at 8 s, 28.5 at 10.5 s and still 25.2 at 12.5 s
    assert leaf_roughness(lakeside.draw(t)) > 1.3 * leaf_roughness(lakeside.draw(8.0))


@pytest.mark.parametrize("t", [3.0, 8.0, 16.0, 20.5])
def test_the_crown_does_not_ripen_outside_late_autumn(t):
    assert curve(t, RIPEN) == 1.0


def test_the_last_leaves_fade_pale_and_grey(lakeside):
    # Arrange: the shaded half of the leaves still on at 13 s, with a target of about
    # (95, 80, 77)
    t = 13.0
    blank = np.zeros((162, 135, 3), np.float32)

    # Act
    img, on = lakeside.crown_leaves(blank, t, float(curve(t, CROWN_FALL)), 1.0)

    # Assert
    dark = on & (lakeside.crown_shade < 0.4) & (lakeside.opening < 0.05)
    r, _, b = np.median(img[dark], axis=0) * 255
    assert r > 85
    assert r - b < 30


def spring_leaves(lakeside, t):
    """The open crown, and which of its dots are darker at ``t`` than on the bare crown."""
    wood = (np.maximum(lakeside.limbs, lakeside.twigs) > 0.3) | lakeside.trunk
    near = wood.copy()
    near[1:] |= wood[:-1]
    near[:-1] |= wood[1:]
    near[:, 1:] |= wood[:, :-1]
    near[:, :-1] |= wood[:, 1:]
    crown = lakeside.crown & ~near
    crown[40:] = False
    drop = (lakeside.draw(19.0) - lakeside.draw(t)) @ LUMA
    return crown, (drop > 30 / 255) & crown, drop


@pytest.mark.parametrize(
    ("t", "cover", "tint"), [(19.6, 0.69, 0.53), (20.0, 0.79, 0.27), (20.4, 0.89, 0.07)]
)
def test_young_leaves_thicken_and_lose_their_bud_tint_as_measured(t, cover, tint):
    # the young leaves' targets: how much of what lies behind them
    # they hide, and how far their colour leans to the bud's
    # (the leaves' tracks are stretched over the spring, so each is read at its new second)
    assert curve(warp("leaf", t), YOUNG) == pytest.approx(cover, abs=0.01)
    assert curve(warp("leaf", t), CHILL) == pytest.approx(tint, abs=0.01)


def clumping(dots, area):
    """How much likelier one of ``dots`` is beside another than anywhere in ``area``."""
    beside = np.zeros(dots.shape, np.float32)
    beside[1:] += dots[:-1]
    beside[:-1] += dots[1:]
    beside[:, 1:] += dots[:, :-1]
    beside[:, :-1] += dots[:, 1:]
    return (beside[dots & area] / 4).mean() / dots[area].mean()


def test_spring_leaves_come_at_random_dots_not_clump_by_clump(lakeside):
    crown, leafed, _ = spring_leaves(lakeside, 19.6)
    assert clumping(leafed, crown) < 1.5


def test_autumn_leaves_fall_one_by_one_all_over_the_crown(lakeside):
    # Arrange: a fifth of the way through the fall
    foliage = float(curve(10.5, FOLIAGE))
    blank = np.zeros((162, 135, 3), np.float32)

    # Act
    _, on = lakeside.crown_leaves(blank, 10.5, foliage, 1.0)

    # Assert: a bare dot is hardly likelier beside another than anywhere
    assert clumping(lakeside.crown & ~on, lakeside.crown) < 1.5


def test_the_first_spring_leaves_darken_the_crown_and_are_greener_and_paler_than_ripe(lakeside):
    # Arrange: the leaves out when a tenth of the crown is, and the same dots at the year's end
    t = float(np.quantile(lakeside.crown_births, 0.1))
    _, leafed, _ = spring_leaves(lakeside, t)
    young = np.median(lakeside.draw(t)[leafed], axis=0)
    ripe = np.median(lakeside.draw(LOOP - 0.1)[leafed], axis=0)

    # Assert: some dots are already darker than the bare crown; and these are young leaves, not
    # the cold grey bud of the old thaw: green, and lighter than they will be when ripe
    assert leafed.sum() > 20
    assert young[1] > young[2]
    assert young @ LUMA > ripe @ LUMA + 0.1


def test_limbs_seen_through_the_thinning_leaves_keep_their_bark_shading(lakeside):
    # Arrange: the thick limbs high in the crown, half of its leaves gone
    y = np.mgrid[0:162, 0:135][0]
    limbs = (lakeside.limbs > 0.5) & (y < 45)
    lum = lakeside.draw(12.0) @ np.array([0.299, 0.587, 0.114], np.float32) * 255

    # Act
    low, middle = np.percentile(lum[limbs], (10, 50))

    # Assert: the targets are 36 and 55; one flat brown gives 36 and 40
    assert middle - low > 8


@pytest.mark.parametrize("t", [3.0, 8.0])
def test_the_crowns_leaves_flicker_in_the_wind_from_frame_to_frame(lakeside, t):
    # Arrange: the leafy top of the crown
    y, x = np.mgrid[0:162, 0:135]
    crown = (y >= 2) & (y < 30) & (x >= 4) & (x < 108)

    # Act: the change in a tenth of a second
    step = np.abs(lakeside.draw(t + 0.1) @ LUMA - lakeside.draw(t) @ LUMA)[crown].mean() * 255

    # Assert: the targets are 2.8 grey levels in summer and 3.4 in autumn
    assert 1.5 < step < 5.0


def rim_bands(lakeside, t):
    """Brightness of the crown at ``t`` by dots from the nearest sky hole's rim (inside > 0)."""
    y, x = np.mgrid[0:162, 0:135]
    reach = np.full(x.shape, -99.0)
    for cx, cy, rx, ry, _ in GAPS:
        reach = np.maximum(reach, (1.0 - np.hypot((x - cx) / rx, (y - cy) / ry)) * np.sqrt(rx * ry))
    lum = lakeside.draw(t) @ np.array([0.299, 0.587, 0.114], np.float32) * 255
    crown = (lakeside.crown | (reach > 0)) & ~lakeside.trunk & (y < 45)
    return lambda lo, hi: lum[crown & (reach >= lo) & (reach < hi)]


@pytest.mark.parametrize("t", [3.3, 8.0])
def test_leaves_round_a_sky_hole_glow_with_its_light(lakeside, t):
    # Arrange
    band = rim_bands(lakeside, t)

    # Act
    rim, deep = band(-1, 0).mean(), band(-6, -4).mean()

    # Assert: the target has the leaves just outside a hole 70-80 levels brighter
    assert rim - deep > 55


@pytest.mark.parametrize("t", [3.3, 8.0])
def test_sky_holes_fade_into_the_leaves_instead_of_breaking_into_specks(lakeside, t):
    # Arrange
    band = rim_bands(lakeside, t)

    # Act
    spread = band(1, 2).std()

    # Assert: the target is 26-28; sky and dark leaf side by side give 40
    assert spread < 32


def test_each_leaf_of_the_crown_catches_the_measured_light(lakeside):
    # Arrange: the measured light, and its broad light without the finest detail
    measured = letters(CROWN_LIGHT) / 35
    broad = box_blur(measured.astype(np.float32), 3)
    crown = lakeside.crown[: len(CROWN_LIGHT)]
    shade = lakeside.crown_shade[: len(CROWN_LIGHT)]

    # Assert: the broad light stays as measured and the finest detail keeps its share
    expected = broad + CROWN_DETAIL * (measured - broad)
    assert np.allclose(shade[crown], expected[crown], atol=1e-5)


def test_each_leaf_of_the_crown_falls_within_its_measured_tenth(lakeside):
    # Arrange: each letter counts tenths of a second, the frames the map was read from
    times = LEAF_DROP + letters(LEAVES_FALL) * TICK
    moments = lakeside.falls[: len(LEAVES_FALL)]

    # Assert
    assert ((moments > times - TICK) & (moments <= times)).all()


@pytest.mark.parametrize("t", [9.0, 11.0, 13.0])
def test_a_leaf_of_the_crown_is_on_until_its_moment_to_fall(lakeside, t):
    # Arrange
    rows = len(LEAVES_FALL)
    crown = lakeside.crown[:rows] & (lakeside.opening[:rows] < 0.05)
    before = crown & (lakeside.falls[:rows] > t + 0.05)
    after = crown & (lakeside.falls[:rows] < t - 0.05)

    # Act
    _, on = lakeside.crown_leaves(np.zeros((162, 135, 3), np.float32), t, 0.5, 1.0)

    # Assert
    assert on[:rows][before].all()
    assert not on[:rows][after].any()


def test_the_leaves_in_front_of_the_trunk_fall_first(lakeside):
    # measured: their letters average 12.6 against 16.8 over the rest of the crown
    crown = lakeside.crown & np.isfinite(lakeside.falls)
    trunk = crown & lakeside.trunk
    assert lakeside.falls[trunk].mean() < lakeside.falls[crown & ~trunk].mean() - 0.5


def crown_leaf_share(lakeside, t):
    """Share of the crown's dots still holding a leaf at ``t``."""
    blank = np.zeros((162, 135, 3), np.float32)
    _, on = lakeside.crown_leaves(blank, t, float(curve(t, CROWN_FALL)), 1.0)
    return on[lakeside.crown].mean()


@pytest.mark.parametrize(
    ("t", "measured"), [(10.0, 0.79), (11.0, 0.57), (12.0, 0.38), (13.0, 0.19)]
)
def test_the_crown_thins_on_the_measured_schedule(lakeside, t, measured):
    # the share of the crown's dots that look more like a leaf
    # than like the bare tree
    assert crown_leaf_share(lakeside, t) == pytest.approx(measured, abs=0.04)


def test_each_leaf_of_the_crown_keeps_its_measured_tenth_as_jitter_on_the_saps_wave(lakeside):
    # Arrange: each letter counts tenths of a second, the frames the map was read from; the
    # leaves' group stretches them over the spring, and the sap's wave from the trunk is the base
    rows = len(LEAVES_RETURN)
    measured = warp("leaf", LEAF_RETURN + letters(LEAVES_RETURN) * TICK)
    wave = sap_time(lakeside.XX, lakeside.YY, lakeside.seed)[:rows]

    # Act: what each leaf's second holds on top of the wave's
    jitter = lakeside.returns[:rows] - wave

    # Assert: it is the measured order, a leaf measured later is born later
    assert np.corrcoef(jitter.ravel(), measured.ravel())[0, 1] > 0.99


def test_every_leaf_of_the_crown_is_back_before_the_year_turns(lakeside):
    assert lakeside.returns[lakeside.crown].max() < LOOP


@pytest.mark.parametrize("t", [24.0, 25.0, 26.0])
def test_a_leaf_of_the_crown_is_back_from_its_moment_to_return(lakeside, t):
    # Arrange
    rows = len(LEAVES_RETURN)
    crown = lakeside.crown[:rows]
    before = crown & (lakeside.returns[:rows] > t + 0.03)
    after = crown & (lakeside.returns[:rows] < t - 0.03)
    assert before.any() and after.any()  # some are yet to come and some are out

    # Act
    _, on = lakeside.crown_leaves(np.zeros((162, 135, 3), np.float32), t, 0.5, 0.0)

    # Assert
    assert not on[:rows][before].any()
    assert on[:rows][after].all()


@pytest.mark.parametrize(
    ("t", "low", "high"),
    [(SAP[0], 0.0, 0.05), ((SAP[0] + SAP[1]) / 2, 0.2, 0.6), (SAP[1] + 0.5, 0.97, 1.0)],
)
def test_the_crown_leafs_out_dot_by_dot_as_the_sap_rises(lakeside, t, low, high):
    # the share of the crown's dots that look more like a leaf than like the bare tree: none as
    # the sap starts at the trunk, some half way across the crown, all just after it reaches the end
    assert low <= crown_leaf_share(lakeside, t) <= high


def twig_share(lakeside, t):
    """Share of the crown, off its limbs, that a bare twig darkens at ``t``."""
    y, x = np.mgrid[0:162, 0:135]
    crown = (y < 36) & (x < 112) & ~((lakeside.limbs > 0.3) | lakeside.trunk)
    img = lakeside.draw(t)
    lum = img @ LUMA
    sky = np.percentile(lum[crown], 80)
    twig = crown & (lum < sky - 60 / 255) & (img[..., 0] - img[..., 2] < 40 / 255)
    return twig.sum() / crown.sum()


def test_the_bare_crown_shows_its_fine_twigs_before_the_snow(lakeside):
    # the target is 0.22 at 13.5 s
    assert twig_share(lakeside, 13.5) > 0.19


def test_the_fine_twigs_all_but_vanish_under_the_winter_snow(lakeside):
    # the target is 0.09 at 17 s
    assert twig_share(lakeside, 17.0) < 0.12


def open_grass(lakeside):
    """Meadow dots below the bank and above the caption, away from the trunk."""
    grass = lakeside.land & ~lakeside.trunk
    grass[:122] = False
    grass[148:, :96] = False
    return grass


def test_the_summer_grass_in_the_sun_is_as_bright_as_measured(lakeside):
    # Arrange
    sun = open_grass(lakeside) & (lakeside.grass.sunlit > 0.85)

    # Act
    lum = np.median(lakeside.draw(3.0)[sun] @ LUMA)

    # Assert: the target is 179
    assert abs(lum - 179 / 255) < 8 / 255


def test_the_grass_ripens_to_a_deeper_gold_as_the_leaves_come_down(lakeside):
    # Arrange: the grass itself, not the orange leaves lying on it
    img = lakeside.draw(12.0)
    warmth = img[..., 0] - img[..., 1]
    grass = open_grass(lakeside) & (warmth < 45 / 255)

    # Act
    ripe = np.median(warmth[grass])

    # Assert: the target has red 27 grey levels over green, against 1 at 8 s
    assert ripe > 22 / 255


def test_the_grass_stays_gold_until_the_snow_covers_it(lakeside):
    # Arrange: the meadow dots still bare late in the snowfall
    img = lakeside.draw(14.6)
    bare = lakeside.land & (lakeside.grass.snow_cover(14.6) < 0.1)
    bare[:122] = False

    # Act
    r, g, _ = np.median(img[bare], axis=0)

    # Assert: the target has red 14 grey levels over green
    assert r - g > 5 / 255


def test_the_bank_is_golden_brown_before_the_snow_comes(lakeside):
    # Arrange: the tufts along the near bank, above the meadow proper
    img = lakeside.draw(13.8)
    bank = (lakeside.YY >= 112) & (lakeside.YY < 122) & ~lakeside.water & ~lakeside.trunk
    bank[:, 110:] = False

    # Act
    r, _, b = np.median(img[bank], axis=0)

    # Assert: the target is (132, 118, 70)
    assert b < 85 / 255
    assert r - b > 50 / 255


def test_fresh_snow_comes_as_a_thickening_veil(lakeside):
    cover = lakeside.grass.snow_cover(14.2)
    partial = (cover > 0.1) & (cover < 0.9)
    assert partial[lakeside.land].mean() > 0.05


@pytest.mark.parametrize(("t", "low", "high"), [(14.0, 0.42, 0.62), (14.2, 0.74, 0.92)])
def test_the_first_snow_whitens_the_open_meadow_at_the_measured_pace(lakeside, t, low, high):
    # the open meadow left of the tree's shade: half white at 14.0 s and 0.82 white at 14.2 s
    cover = lakeside.grass.snow_cover(t)[122:136, 10:60][lakeside.land[122:136, 10:60]]
    assert low < cover.mean() < high


def test_each_dot_of_snow_comes_at_its_own_moment(lakeside):
    # neighbours in one patch of meadow do not all whiten at once: the edge is ragged
    settles = lakeside.grass.settles[122:136, 10:60]
    assert np.abs(np.diff(settles, axis=1)).mean() > 0.1


@pytest.mark.parametrize("t", [0.5, 3.0, 5.0, 8.5, 12.5, 14.0, 17.0, 20.5])
def test_sparkles_stay_near_the_glints_track(lakeside, t):
    lakeside.draw(t)
    assert lakeside.stats["sparkles"] == pytest.approx(curve(t, GLINTS), rel=0.3)


def test_caption_before_the_first_frame_names_the_scene():
    assert Lakeside(seed=7).caption() == "lakeside"
