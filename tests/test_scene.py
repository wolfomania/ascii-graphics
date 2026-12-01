import dataclasses

import numpy as np
import pytest

from dotscape.render.compositor import Compositor, FrameOptions
from dotscape.scenes import SCENES, get_scene
from dotscape.scenes.base import Look, Scene
from dotscape.scenes.lakeside import Lakeside
from dotscape.seasons import T_SEASON


class Bare(Scene):
    """The smallest scene that can be built: it keeps the base class's caption."""

    name = "bare"

    def draw(self, t):
        return np.zeros((self.height, self.width, 3), np.float32)


def test_registry_rejects_unknown_scene():
    with pytest.raises(ValueError, match="meadow"):
        get_scene("nope")


def test_registry_names_every_scene_when_rejecting_an_unknown_one():
    with pytest.raises(ValueError) as error:
        get_scene("nope")
    assert all(name in str(error.value) for name in SCENES)


def test_registry_builds_lakeside_with_the_given_seed():
    scene = get_scene("lakeside", seed=3)
    assert isinstance(scene, Lakeside) and scene.seed == 3 and scene.name == "lakeside"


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


def test_look_is_immutable_and_its_defaults_describe_a_valid_dot():
    look = Look()
    assert look.pitch >= 2.0
    assert 0.0 < look.inner < look.outer
    assert 0.0 <= look.gap < 1.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        look.pitch = 3.0


def test_scene_without_its_own_look_uses_the_default_one():
    assert Bare.look == Look()


@pytest.mark.parametrize("name", sorted(SCENES))
def test_every_scene_default_frame_has_even_sides_so_it_can_be_exported(name):
    comp = Compositor(get_scene(name), FrameOptions())
    assert comp.size[0] % 2 == 0 and comp.size[1] % 2 == 0


def test_caption_puts_the_season_first_then_at_most_five_stats():
    scene = Bare()
    scene.stats = {"season": "autumn", "a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6}
    assert scene.caption() == "autumn    a 1    b 2    c 3    d 4    e 5"


def test_caption_without_a_season_starts_with_the_scene_name():
    scene = Bare()
    scene.stats = {"x": 1}
    assert scene.caption() == "bare    x 1"


def test_caption_before_the_first_frame_is_just_the_scene_name():
    assert Bare().caption() == "bare"


def test_caption_of_a_drawn_meadow_starts_with_its_season(meadow):
    meadow.draw(3.0)
    parts = meadow.caption().split("    ")
    assert parts[0] == meadow.stats["season"]
    assert 1 < len(parts) <= 6


def test_scene_does_not_loop_unless_it_says_so():
    assert Bare().loop == 0.0
