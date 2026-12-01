import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest  # noqa: E402

from dotscape.render.compositor import init_pygame  # noqa: E402
from dotscape.scenes import get_scene  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _pygame():
    init_pygame(headless=True)


@pytest.fixture(scope="session")
def meadow():
    return get_scene("meadow", seed=7)
