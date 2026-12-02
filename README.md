# ascii-graphics

Chill seasons in ASCII graphics.

<p align="center"><img src="docs/lakeside.webp" width="360" alt="A willow over a lake with a swing, drawn in dots, through summer, autumn and winter"></p>

## Run

Requires Python 3.12+, `uv` and, for video export, `ffmpeg`.

```bash
uv run dotscape                                 # play in a window
uv run dotscape render lakeside.mp4             # export the 21 s loop at 720x1280
uv run dotscape --shape round render round.mp4  # rounded, its edges fading to black
```
