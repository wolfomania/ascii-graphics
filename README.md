# dotscape

Procedural dot-matrix scenes drawn entirely by code, with a live panel that shows the scene's own source as it runs.

<p align="center"><img src="docs/preview.jpg" width="360" alt="Summer frame: a tree by a mountain pond, rendered as glowing dots, with the source code panel below"></p>

![Spring, summer, autumn and winter frames](docs/seasons.jpg)

No images are loaded, traced or converted. Every dot comes from maths:

- **Fractal value noise** for clouds, mountain ridges, grass, ice and foliage.
- **A recursive branching rule** for the tree, grown once from a seed.
- **Sine waves** for wind, gusts, water wobble and flicker.
- **Stateless particles** (petals, falling leaves, fireflies, birds, snow). Each one's position is a pure function of time.

The year cycles spring → summer → autumn → winter every 24 seconds. Leaves bud, blossom, turn and fall. Snow settles and melts, the pond freezes, and the lantern lights up as the evenings draw in.

## Install

Requires Python 3.12+ and, for video export, `ffmpeg` on `PATH`.

```bash
git clone <this repo> && cd dotscape
uv sync            # or: pip install -e .
```

## Usage

```bash
uv run dotscape                          # play live in a window
uv run dotscape render out.mp4           # export one full loop (720x1280, 30 fps)
uv run dotscape render out.mp4 --seconds 10 --fps 60
uv run dotscape still frame.png --t 14   # one frame at t = 14 s
```

Global options go before the command:

| Option | Effect |
|---|---|
| `--scene NAME` | Scene to draw (default `meadow`). |
| `--seed N` | Grows a different tree and scatters different particles. |
| `--cell PX` | Size of one dot in screen pixels (default 6). |
| `--no-code` | Hide the source panel. |
| `--no-dither` | Skip the palette and Bayer dithering. |
| `--handle TEXT` | Caption in the lower-left corner. |

Live window keys: `space` pause, `←`/`→` seek one second, `c` toggle the code panel, `s` screenshot, `q` quit.

## How it works

```
scene.draw(t)          120x144 float RGB canvas, pure function of t
  │  traced by sys.settrace → list of executed source lines
  ▼
palette.quantize       4x4 Bayer ordered dither onto a ~70-colour palette
  ▼
DotRenderer            nearest-scale ×cell, multiply by a round-dot mask,
                       add blurred haze between dots and bloom on bright ones
  ▼
Compositor             caption overlay + CodePanel (tokenizer-highlighted
                       source, scrolls to follow the executed lines)
  ▼
window (pygame)  |  MP4 (raw RGB piped into ffmpeg)  |  PNG
```

| Module | Role |
|---|---|
| `noise.py` | Seeded value noise, fBm and 1D ridges; table lookup, no dependencies. |
| `draw.py` | Vectorised primitives: blend, capsules, disc stamping, blob fields, box blur. |
| `seasons.py` | Season weights and derived `Year` values (leafage, snow) as functions of time. |
| `palette.py` | Palette ramps, nearest-colour lookup table, ordered dithering. |
| `scenes/meadow.py` | The scene. It is also the file shown in the code panel. |
| `render/dots.py` | Low-res image → dot grid using pygame blits (C-speed at full resolution). |
| `render/tracer.py` | Records executed lines of the scene file, capping loop repeats. |
| `render/codepanel.py` | Editor-style panel with syntax highlighting and smooth scrolling. |
| `render/compositor.py` | Assembles a frame. |
| `export.py`, `cli.py` | MP4/PNG output and the command line. |

Because `draw(t)` holds no state between frames, live playback, seeking and export all produce identical frames.

## Writing a scene

Subclass `dotscape.scenes.base.Scene`, implement `draw(t) -> (height, width, 3) float32`, fill `self.stats` with whatever the caption should show, and register the class in `scenes/__init__.py`. Write the code to be read: it appears on screen.

## Development

```bash
uv run pytest --cov=dotscape    # tests and coverage
uv run ruff check src tests
```

## Prior art

- [dang0321/code-art](https://github.com/dang0321/code-art): Python scenes shown next to their own scrolling source.
- [alexmojaki/heartrate](https://github.com/alexmojaki/heartrate): live line-execution visualisation with `sys.settrace`.
- [ty-porter/RGBMatrixEmulator](https://github.com/ty-porter/RGBMatrixEmulator): LED-dot rendering of pixel buffers.

dotscape is an independent implementation and contains no code from these projects.

## License

MIT. See [LICENSE](LICENSE).
