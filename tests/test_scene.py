import dataclasses

import numpy as np
import pytest

from dotscape.render.compositor import Compositor, FrameOptions
from dotscape.scenes import SCENES, get_scene
from dotscape.scenes.base import Look, Scene
from dotscape.scenes.lakeside import Lakeside


class Bare(Scene):
    """The smallest scene that can be built: it keeps the base class's caption."""

    name = "bare"

    def draw(self, t):
        return np.zeros((self.height, self.width, 3), np.float32)


def test_registry_rejects_unknown_scene():
    with pytest.raises(ValueError, match="lakeside"):
        get_scene("nope")


def test_registry_names_every_scene_when_rejecting_an_unknown_one():
    with pytest.raises(ValueError) as error:
        get_scene("nope")
    assert all(name in str(error.value) for name in SCENES)


def test_registry_builds_lakeside_with_the_given_seed():
    scene = get_scene("lakeside", seed=3)
    assert isinstance(scene, Lakeside) and scene.seed == 3 and scene.name == "lakeside"


def test_draw_is_a_pure_function_of_time(lakeside):
    a = lakeside.draw(5.5)
    lakeside.draw(17.0)
    assert np.array_equal(a, lakeside.draw(5.5))


def test_every_scene_has_readable_source():
    for cls in SCENES.values():
        assert any("def draw" in line for line in cls.source_lines())


@pytest.mark.parametrize("t", [0.0, 3.3, 11.7, 20.05])
def test_animation_loops_seamlessly(lakeside, t):
    assert np.array_equal(lakeside.draw(t), lakeside.draw(t + lakeside.loop))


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


def test_caption_of_a_drawn_lakeside_starts_with_its_season(lakeside):
    lakeside.draw(3.0)
    parts = lakeside.caption().split("    ")
    assert parts[0] == lakeside.stats["season"] == "summer"
    assert 1 < len(parts) <= 6


def test_scene_does_not_loop_unless_it_says_so():
    assert Bare().loop == 0.0
