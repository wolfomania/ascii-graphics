# AGENTS.md

ascii-graphics draws procedural dot-matrix scenes in Python 3.12+ with numpy and pygame-ce. The package and the command are both named `dotscape`.

## Commands

- `uv run dotscape` plays the default scene, `lakeside`, in a window.
- `uv run dotscape --scene <name> still out.png --t 8` saves the frame at 8 seconds.
- `uv run dotscape --scene <name> render out.mp4` exports one loop at 30 fps and needs ffmpeg. Put `--shape round` before `render` to fade the corners. A clip of 60 frames or more renders on up to 4 processes, which rebuild the scene from its name and seed; `--workers 1` keeps it to one.
- `uv run pytest` runs the tests, and `uv run ruff check` lints.

## Scene contract

- A scene subclasses `Scene` in `src/dotscape/scenes/base.py` and sets `name`, `width` and `height`; `look` sets the dot pitch and glow.
- `draw(t)` returns a `(height, width, 3)` float32 RGB canvas with values from 0 to 1. It keeps no state between frames, so any `t` renders the same live and exported.
- `loop` returns the seconds after which the animation repeats; 0 means never.
- Register the class in `SCENES` in `src/dotscape/scenes/__init__.py`.
- `src/dotscape/render/` turns the canvas into dots and adds the caption. Scenes never draw dots themselves.
- `tests/test_scene.py` contains the smallest working scene.

## Boundaries

- The lakeside scene (`src/dotscape/scenes/lakeside*.py`) is finished. Build new scenes in new modules.
- Keep each module under 800 lines.
- Add no dependencies beyond numpy and pygame-ce.
