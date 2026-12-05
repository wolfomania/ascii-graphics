# ascii-graphics

Chill seasons in ASCII graphics. [Watch it in your browser](https://wolfomania.github.io/ascii-graphics/).

<p align="center"><img src="docs/lakeside.webp" width="360" alt="Animated dot-matrix art: a willow over a lake with a swing, through summer, autumn, winter and spring"></p>

ascii-graphics is relaxing, looping dot-matrix generative art: a lakeside landscape drawn in glowing dots. A willow leans over a lake, and a swing hangs from its low limb. Summer, autumn, winter and spring pass in 28 seconds on a grid of 135 × 162 dots: the leaves turn and fall, snow settles and melts, a brood of ducks crosses the lake in a spring shower that ends in a rainbow, and the swing keeps moving. Python and numpy compute every frame.

## Run

Run it straight from GitHub with `uv`:

```bash
uvx --from git+https://github.com/wolfomania/ascii-graphics dotscape
```

From a clone, with Python 3.12+, `uv` and, for video export, `ffmpeg`:

```bash
uv run dotscape                                 # play in a window
uv run dotscape render lakeside.mp4             # export the 28 s loop at 720x864
uv run dotscape --shape round render round.mp4  # rounded, its edges fading to black
```
