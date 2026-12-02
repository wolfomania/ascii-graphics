# dotscape

Procedural dot-matrix scenes drawn entirely by code, with a live panel that shows the scene's own source as it runs.

<p align="center"><img src="docs/preview.jpg" width="360" alt="Summer frame: a tree by a mountain pond, rendered as glowing dots, with the source code panel below"></p>

![Spring, summer, autumn and winter frames](docs/seasons.jpg)

No images are loaded or converted. Every dot comes from maths:

- **Fractal value noise** for clouds, mountain ridges, grass, ice and foliage.
- **A recursive branching rule** for meadow's tree, grown once from a seed.
- **Sine waves** for wind, gusts, water wobble and flicker.
- **Stateless particles** (petals, falling leaves, fireflies, birds, snow). Each one's position is a pure function of time.

## Scenes

Choose a scene with `--scene`. Both render 720x1280 at their default dot pitch: a 720x864 picture above a 416 px code panel.

- **`meadow`** (default). A lone tree by a mountain pond, pictured above. The year cycles spring → summer → autumn → winter every 24 seconds: leaves bud, blossom, turn and fall, snow settles and melts, the pond freezes, and the lantern lights up as the evenings draw in.
- **`lakeside`**. A willow leans over a lake, and a swing hangs from its low limb. Summer, autumn and winter pass in a seamless 21-second loop, with falling leaves, leaping fish, a butterfly and a winter snowfall.

![Lakeside, round version, in summer, autumn and winter](docs/lakeside.jpg)

**Credit:** `lakeside` recreates a piece by the Instagram artist `@dwcminh.ascii`, with the artist's permission. The code is new: element placement was measured from the artist's published video, and none of the artist's source code was used.

## Install

Requires Python 3.12+ and, for video export, `ffmpeg` on `PATH`.

```bash
git clone <this repo> && cd dotscape
uv sync            # or: pip install -e .
```

## Usage

### Meadow (default scene)

```bash
uv run dotscape play                     # play live in a window
uv run dotscape render out.mp4           # export one full loop (720x1280, 30 fps)
uv run dotscape render out.mp4 --seconds 10 --fps 60
uv run dotscape still frame.png --t 14   # one frame at t = 14 s
```

### Lakeside

Put `--scene lakeside` before the command.

```bash
uv run dotscape --scene lakeside play                    # play live in a window
uv run dotscape --scene lakeside render lakeside.mp4     # export the full 21 s loop (720x1280, 30 fps)
uv run dotscape --scene lakeside still frame.png --t 10  # one frame at t = 10 s
```

### Round picture

`--shape round` cuts the picture's corners and fades them into `--background`. Quote the colour: an unquoted `#` starts a shell comment.

```bash
uv run dotscape --scene lakeside --shape round --background '#0b0f14' render lakeside-round.mp4
```

### Options

Global options go before the command:

| Option | Effect |
|---|---|
| `--scene {lakeside,meadow}` | Scene to draw (default `meadow`). |
| `--seed SEED` | Seeds the noise and the particle scatter (default 7). Meadow also grows a different tree. |
| `--cell CELL` | Dot pitch in screen pixels, at least 2. Default: the scene's own (meadow 6, lakeside 5.33). |
| `--no-code` | Hide the source panel. |
| `--no-dither` | Skip the palette and Bayer dithering. No effect on lakeside, which does not dither. |
| `--handle HANDLE` | Credit above the stats, in the lower-left corner. Default: the scene's own (`@dotscape` for meadow, `@dwcminh.ascii` for lakeside). |
| `--shape {square,round}` | Outline of the picture (default `square`). `round` cuts the corners and fades them into `--background`. |
| `--background BACKGROUND` | Colour the round corners fade into: `#rrggbb`, `#rgb`, `black` or `white`; the `#` is optional (default `#000000`). |
| `--corner CORNER` | Round corner radius as a fraction of the picture's shorter side, 0 to 0.5 (default 0.16). |
| `--feather FEATHER` | Width of the round corner fade in pixels (default 30). |

Command options go after the command:

| Option | Effect |
|---|---|
| `play --scale SCALE` | Window scale; 0 fits the screen (default 0). |
| `render --seconds SECONDS` | Length of the export; 0 exports one full loop (default 0). |
| `render --fps FPS` | Frames per second (default 30). |
| `render --start START` | Time in seconds at which the export starts (default 0). |
| `still --t T` | Time in seconds of the frame (default 8). |

MP4 video needs an even width and height. When a `--cell` gives an odd frame size (lakeside is 135 dots wide, so an odd whole-number `--cell` such as 3, 5 or 7 does), `render` drops the last pixel column or row.

Live window keys: `space` pause, `←`/`→` seek one second, `c` toggle the code panel, `s` screenshot, `q` quit.

## How it works

```
scene.draw(t)          float RGB canvas, pure function of t
                       (meadow 120x144 dots, lakeside 135x162)
  │  traced by sys.settrace → list of executed source lines
  ▼
palette.quantize       4x4 Bayer ordered dither onto a ~70-colour palette
                       (skipped when the scene's dither strength is 0)
  ▼
DotRenderer            nearest-scale ×cell, multiply by a round-dot mask,
                       add blurred haze between dots and bloom on bright ones
  ▼
Outline                --shape round: each dot fades into the background
                       colour toward the corners (square: unchanged)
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
| `cells.py` | Geometry on the cell canvas: measured profiles, polygons, soft strokes, rank stretch, particle splats. |
| `seasons.py` | Meadow's season weights and derived `Year` values (leafage, snow) as functions of time. |
| `palette.py` | Palette ramps, nearest-colour lookup table, ordered dithering. |
| `scenes/base.py` | The `Scene` contract and `Look`: a scene's dot pitch, dot shape, glow, dither strength and credit handle. |
| `scenes/meadow.py`, `scenes/lakeside.py` | The scenes. The selected scene's file is the one shown in the code panel. |
| `scenes/lakeside_wood.py` | The willow's trunk, limbs and twigs as Bézier curves, with bark light and shade. |
| `scenes/lakeside_leaves.py` | Crown leaves: clumps, ragged sky holes, shade spread, autumn withering and fall order. |
| `scenes/lakeside_strands.py` | The hanging strands: the curtain of leaves and the trails below it, sway and flutter, and each leaf's withering, fall and spring return at its measured moment. |
| `scenes/lakeside_strand_maps.py` | Measured strand maps, one letter per dot: the leaves of the trails, when each strand leaf withers, falls and grows back, and when the sky shows under the crown's edge. |
| `scenes/lakeside_bare_maps.py` | The bare winter strands as measured, one letter per dot: where each one hangs and how lit it is. |
| `scenes/lakeside_sky.py` | Sky, hills and the far shore's tree line in each season, mixed on their own timeline. |
| `scenes/lakeside_light.py` | Light on the lake: the shafts of sunlight, the sun's glare and its flicker, the sparkles, and the water's colours by row in each season. |
| `scenes/lakeside_time.py` | The lakeside's clock: the 21 s year and its looping keyframe tracks. |
| `scenes/lakeside_colour.py` | Colours from 0-255 values, one per season, and ramps between evenly spaced stops. |
| `scenes/lakeside_grass.py` | The meadow and the near bank: grass lit dot by dot as measured, the tree's shade leaving and coming back, and snow that comes, lies and melts dot by dot as measured. |
| `scenes/lakeside_grass_maps.py` | Measured grass light, one letter per dot: in summer, under the bare tree and in winter's grey light, and when each dot turns as the leaves fall; and which dots of the near bank are grass. |
| `scenes/lakeside_snow_maps.py` | Measured snow, one letter per dot: how white it lies in deep winter, and when each dot whitens and melts. |
| `scenes/lakeside_maps.py` | Other measured maps: the meadow's shade order, snow drifts, and when snow settles and melts (one digit per patch); the crown's light, and when each crown leaf falls and grows back (one letter per dot). |
| `render/dots.py` | Low-res image → dot grid using pygame blits (C-speed at full resolution). |
| `render/shape.py` | Square or round outline; fades the corners of a round picture into the background colour. |
| `render/tracer.py` | Records executed lines of the scene file, capping loop repeats. |
| `render/codepanel.py` | Editor-style panel with syntax highlighting and smooth scrolling. |
| `render/compositor.py` | Assembles a frame. |
| `export.py`, `cli.py` | MP4/PNG output and the command line. |

Because `draw(t)` holds no state between frames, live playback, seeking and export all produce identical frames.

## Writing a scene

Subclass `dotscape.scenes.base.Scene`, implement `draw(t) -> (height, width, 3) float32`, fill `self.stats` with whatever the caption should show, and register the class in `scenes/__init__.py`. Set `look = Look(...)` to change the scene's defaults for dot pitch, dither and credit handle. Write the code to be read: it appears on screen.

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
