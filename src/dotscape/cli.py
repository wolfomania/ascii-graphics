"""Command line: play a scene live, export a video, or save a still."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

from .render.compositor import Compositor, FrameOptions, init_pygame
from .render.shape import Shape, parse_colour
from .scenes import SCENES, get_scene

HELP_KEYS = "space pause · ←/→ seek 1s · c code panel · s screenshot · q quit"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dotscape", description=__doc__)
    p.add_argument("--scene", default="meadow", choices=sorted(SCENES))
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--cell", type=float, default=None, help="dot pitch in screen pixels (default: per scene)"
    )
    p.add_argument("--no-code", action="store_true", help="hide the source panel")
    p.add_argument("--no-dither", action="store_true", help="skip the palette and dithering")
    p.add_argument("--handle", default=None, help="credit above the stats (default: per scene)")
    p.add_argument(
        "--shape", choices=("square", "round"), default="square", help="outline of the picture"
    )
    p.add_argument(
        "--background",
        default="#000000",
        help="colour the round corners fade into: #rrggbb, #rgb, black or white",
    )
    p.add_argument(
        "--corner",
        type=float,
        default=0.16,
        help="round corner radius, fraction of the shorter side (0 to 0.5)",
    )
    p.add_argument("--feather", type=float, default=30.0, help="round corner fade, in pixels")
    sub = p.add_subparsers(dest="command")

    play = sub.add_parser("play", help="open a window and play live (default)")
    play.add_argument("--scale", type=float, default=0.0, help="window scale; 0 = fit screen")

    video = sub.add_parser("render", help="export an MP4")
    video.add_argument("output", type=Path)
    video.add_argument("--seconds", type=float, default=0.0, help="0 = one full loop")
    video.add_argument("--fps", type=int, default=30)
    video.add_argument("--start", type=float, default=0.0)

    still = sub.add_parser("still", help="save one frame as PNG")
    still.add_argument("output", type=Path)
    still.add_argument("--t", type=float, default=8.0, help="time in seconds")
    return p


def make_shape(args: argparse.Namespace) -> Shape:
    try:
        return Shape(args.shape, args.corner, args.feather, parse_colour(args.background))
    except ValueError as exc:
        raise SystemExit(f"dotscape: {exc}") from None


def make_compositor(args: argparse.Namespace, fps: int = 30) -> Compositor:
    if args.cell is not None and not (math.isfinite(args.cell) and args.cell >= 2):
        raise SystemExit("--cell must be a finite number, at least 2")
    opts = FrameOptions(
        cell=args.cell,
        show_code=not args.no_code,
        dither=0.0 if args.no_dither else None,
        handle=args.handle,
        fps=fps,
        shape=make_shape(args),
    )
    return Compositor(get_scene(args.scene, args.seed), opts)


def cmd_render(args: argparse.Namespace) -> int:
    from .export import render_video, video_size

    if args.fps < 1:
        raise SystemExit("--fps must be at least 1")
    if args.seconds < 0:
        raise SystemExit("--seconds must not be negative")
    init_pygame(headless=True)
    comp = make_compositor(args, args.fps)
    seconds = args.seconds or comp.scene.loop or 10.0

    def progress(done: int, total: int) -> None:
        if done % args.fps == 0 or done == total:
            print(f"\r{done}/{total} frames", end="", file=sys.stderr, flush=True)

    frames = render_video(comp, args.output, seconds, args.fps, args.start, progress)
    w, h = video_size(comp.size)
    print(f"\nwrote {args.output} ({frames} frames, {w}x{h})")
    return 0


def cmd_still(args: argparse.Namespace) -> int:
    from .export import render_still

    init_pygame(headless=True)
    render_still(make_compositor(args), args.output, args.t)
    print(f"wrote {args.output}")
    return 0


def cmd_play(args: argparse.Namespace) -> int:  # pragma: no cover - needs a display
    import pygame

    init_pygame(headless=False)
    comp = make_compositor(args)
    screen_h = pygame.display.get_desktop_sizes()[0][1]

    def open_window(comp: Compositor) -> tuple[pygame.Surface, tuple[int, int]]:
        # fit the screen unless a scale was given; redone when the panel toggles
        scale = getattr(args, "scale", 0.0) or min(1.0, 0.9 * screen_h / comp.size[1])
        size = (int(comp.size[0] * scale), int(comp.size[1] * scale))
        return pygame.display.set_mode(size), size

    window, win_size = open_window(comp)
    pygame.display.set_caption(f"dotscape · {args.scene}   ({HELP_KEYS})")
    clock = pygame.time.Clock()
    t, paused, last = 0.0, False, time.perf_counter()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return 0
            if event.type != pygame.KEYDOWN:
                continue
            if event.key in (pygame.K_q, pygame.K_ESCAPE):
                return 0
            if event.key == pygame.K_SPACE:
                paused = not paused
            elif event.key == pygame.K_RIGHT:
                t += 1.0
            elif event.key == pygame.K_LEFT:
                t = max(0.0, t - 1.0)
            elif event.key == pygame.K_c:
                args.no_code = not args.no_code
                comp = make_compositor(args)
                window, win_size = open_window(comp)
            elif event.key == pygame.K_s:
                name = f"dotscape-{args.scene}-{t:06.2f}.png"
                pygame.image.save(window, name)
                print(f"saved {name}")
        now = time.perf_counter()
        if not paused:
            t += now - last
        last = now
        frame = comp.frame(t, fps=clock.get_fps())
        if frame.get_size() != win_size:
            frame = pygame.transform.smoothscale(frame, win_size)
        window.blit(frame, (0, 0))
        pygame.display.flip()
        clock.tick(30)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "render":
        return cmd_render(args)
    if args.command == "still":
        return cmd_still(args)
    return cmd_play(args)


if __name__ == "__main__":
    raise SystemExit(main())
