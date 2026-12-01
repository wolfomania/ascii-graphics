import numpy as np
import pytest

from dotscape.scenes import SCENES, get_scene
from dotscape.seasons import T_SEASON


def test_registry_rejects_unknown_scene():
    with pytest.raises(ValueError, match="meadow"):
        get_scene("nope")


def test_draw_returns_canvas_in_range(meadow):
    img = meadow.draw(3.0)
    assert img.shape == (meadow.height, meadow.width, 3)
    assert img.dtype == np.float32
    assert img.min() >= 0.0 and img.max() <= 1.0


def test_draw_is_a_pure_function_of_time(meadow):
    a = meadow.draw(5.5)
    meadow.draw(17.0)
    assert np.array_equal(a, meadow.draw(5.5))


def test_seed_changes_the_tree():
    assert get_scene("meadow", 1).branches != get_scene("meadow", 2).branches


@pytest.mark.parametrize(
    ("k", "stat"), [(0, "petals"), (1, "fireflies"), (2, "falling"), (3, "flakes")]
)
def test_each_season_brings_its_particles(meadow, k, stat):
    meadow.draw(k * T_SEASON + T_SEASON / 2)
    assert meadow.stats[stat] > 0


def test_winter_is_brighter_on_the_ground_than_summer(meadow):
    summer = meadow.draw(T_SEASON * 1.5)[120:].mean()
    winter = meadow.draw(T_SEASON * 3.5)[120:].mean()
    assert winter > summer + 0.2


def test_every_scene_has_readable_source():
    for cls in SCENES.values():
        assert any("def draw" in line for line in cls.source_lines())


@pytest.mark.parametrize("t", [0.0, 3.3, 11.7, 20.05])
def test_animation_loops_seamlessly(meadow, t):
    # draw(t) and draw(t + loop) must match; allow a few pixels where a particle
    # sits exactly on a rounding boundary
    a, b = meadow.draw(t), meadow.draw(t + meadow.loop)
    differing = (np.abs(a - b) > 1e-3).any(-1).mean()
    assert differing < 0.002
