"""meadow: a lone tree by a mountain pond, turning through the year.

Nothing here is loaded from disk. Every dot comes from the maths below:
fractal noise for clouds, ridges, grass and leaves; a recursive branching rule
for the tree; sine waves for wind and water; particles that are pure functions
of time, so any frame can be drawn on its own.
"""

from __future__ import annotations

import numpy as np

from ..draw import C, add_glow, blend, blob_field, hexc, mix, put, smooth, stamp
from ..noise import fbm, hash2, ridge1, value2
from ..seasons import LOOP, Year, current
from .base import Scene

F32 = np.float32
TAU = 2 * np.pi

W, H = 120, 144
HORIZON = 66  # where the mountains meet the pond
BASE = (34.0, 136.0)  # foot of the trunk
LANTERN = (104, 104)  # top of the lantern post

SKY = {  # (zenith, horizon) for each season
    "spring": (hexc("5f7fa3"), hexc("dce9f2")),
    "summer": (hexc("41587a"), hexc("b3cde0")),
    "autumn": (hexc("41587a"), hexc("e0b48a")),
    "winter": (hexc("5a6878"), hexc("c9d5e2")),
}
GRASS = {  # (shadow, sunlit)
    "spring": (hexc("2e5c2a"), hexc("a8dc6c")),
    "summer": (hexc("1c3d17"), hexc("8cb83c")),
    "autumn": (hexc("4d3222"), hexc("f7b843")),
    "winter": (hexc("7f8fa2"), hexc("e6edf5")),
}
LEAF = {
    "spring": (hexc("4f8a37"), hexc("d2f0a0")),
    "summer": (hexc("1c3d17"), hexc("8cb83c")),
    "autumn": (hexc("a2360e"), hexc("fbe07a")),
    "winter": (hexc("352218"), hexc("6b4a31")),
}
BARK = (hexc("21150f"), hexc("6b4a31"))
SNOW = hexc("e6edf5")
WATER = (hexc("0b3a4a"), hexc("2ea7a8"))
BLOSSOM = hexc("f5b8cc")
WARM = hexc("ffd860")


def turns(t: float, n: int) -> float:
    # an angle that makes exactly n full turns per year, so the loop is seamless
    return n * TAU * (t % LOOP) / LOOP


def laps(t: float, n: int) -> float:
    # a counter that runs from 0 to n over one year
    return n * (t % LOOP) / LOOP


def orbit(t: float, r: float) -> tuple[float, float]:
    # walk once round a circle in noise space per year: drifts, yet returns home
    a = turns(t, 1)
    return r * float(np.cos(a)), r * float(np.sin(a))


def season_mix(table: dict, w: np.ndarray, i: int) -> np.ndarray:
    # weighted sum of one colour from each season's pair
    return sum(float(w[k]) * table[name][i] for k, name in enumerate(table))


class Meadow(Scene):
    name = "meadow"
    width, height = W, H

    def __init__(self, seed: int = 7) -> None:
        super().__init__(seed)
        self.YY, self.XX = np.mgrid[0:H, 0:W].astype(F32)
        x = np.arange(W, dtype=F32)
        self.shore = 102 + 2.5 * np.sin(x * 0.07) + 3 * ridge1(x * 0.1, seed)
        self.ground = self.YY >= self.shore[None, :]
        self.grain = fbm(self.XX * 0.18, self.YY * 0.18, seed + 3)
        self.branches, self.tips = self.grow()
        self.wx, self.wy, self.wr = self.wood_points()
        # a fixed table of random numbers: rand[k, i] is the k-th trait of particle i
        self.rand = hash2(np.arange(256)[None, :], np.arange(16)[:, None], seed)

    @property
    def loop(self) -> float:
        return LOOP

    # ---- the tree is grown once, from the seed ---------------------------------
    def grow(self):
        rng = np.random.default_rng(self.seed)
        branches, tips = [], []

        def branch(x, y, angle, length, width, depth):
            x2 = x + np.cos(angle) * length
            y2 = y + np.sin(angle) * length
            branches.append((x, y, x2, y2, width, depth))
            if depth <= 2:  # the outer twigs carry the leaves
                tips.append((x2, y2))
            if depth == 0:
                return
            for side in (-1, 1):
                turn = side * rng.uniform(0.32, 0.6) + 0.05  # a slight lean toward the pond
                shrink = rng.uniform(0.6, 0.74)
                branch(x2, y2, angle + turn, length * shrink, width * 0.68, depth - 1)
            if rng.random() < 0.35:
                branch(x2, y2, angle + rng.normal(0, 0.2), length * 0.6, width * 0.6, depth - 1)

        branch(*BASE, -TAU / 4 + 0.05, 30.0, 4.2, 6)
        return branches, np.array(tips, F32)

    def wood_points(self):
        # every branch as a row of points half a dot apart, each with its radius
        xs, ys, rs = [], [], []
        for x1, y1, x2, y2, width, _depth in self.branches:
            u = np.linspace(0, 1, int(np.hypot(x2 - x1, y2 - y1) * 2) + 2, dtype=F32)
            xs.append(x1 + (x2 - x1) * u)
            ys.append(y1 + (y2 - y1) * u)
            rs.append(np.full_like(u, max(width, 0.5)))
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(rs)

    # ---- one frame -------------------------------------------------------------
    def draw(self, t: float) -> np.ndarray:
        year = Year.at(t)
        w = np.array([year.spring, year.summer, year.autumn, year.winter], F32)
        wind = self.wind(t)
        self.stats = {"season": current(t), "wind": f"{wind:+.2f}"}
        img = self.sky(t, w)
        img = self.mountains(img, year)
        img = self.pond(img, t, year)
        img = self.meadow(img, t, w, year, wind)
        img = self.lantern(img, t, year)
        img = self.tree(img, t, w, year, wind)
        img = self.petals(img, t, year, wind)
        img = self.falling(img, t, year, wind)
        img = self.fireflies(img, t, year)
        img = self.birds(img, t, year)
        img = self.snow(img, t, year, wind)
        img = self.rays(img, t, year)
        return np.clip(img, 0.0, 1.0)

    def wind(self, t: float) -> float:
        # two slow sines that drift in and out of step feel like gusts
        return float(np.sin(turns(t, 3)) * 0.6 + np.sin(turns(t, 9) + 1.0) * 0.25)

    def sky(self, t, w):
        top, low = season_mix(SKY, w, 0), season_mix(SKY, w, 1)
        k = smooth(self.YY / HORIZON) ** 0.8
        img = mix(np.broadcast_to(top, (H, W, 3)), np.broadcast_to(low, (H, W, 3)), k)
        ox, oy = orbit(t, 1.2)
        clouds = fbm(self.XX * 0.035 + ox, self.YY * 0.09 + oy, self.seed + 11, octaves=3)
        cover = smooth((clouds - 0.52) / 0.18) * smooth((HORIZON - 8 - self.YY) / 30)
        return blend(img, low * 0.4 + 0.6, cover * 0.7)

    def mountains(self, img, year):
        x = np.arange(W, dtype=F32)
        far = HORIZON - 6 - 22 * ridge1(x * 0.025 + 3.0, self.seed + 5)
        near = HORIZON - 1 - 10 * ridge1(x * 0.05 + 40.0, self.seed + 6)
        haze = img[HORIZON - 1, 0]
        in_far = self.YY >= far[None, :]
        img = blend(img, mix(haze, hexc("41587a"), 0.5), in_far * 0.85)
        # snow caps sit on the far peaks all year, and creep down in winter
        cap = in_far & (self.YY < far[None, :] + 2 + 9 * year.snow) & (far[None, :] < HORIZON - 16)
        img = blend(img, SNOW, cap * 0.8)
        hill = mix(hexc("1c3d17"), hexc("7f8fa2"), year.snow)
        return blend(img, mix(hill, haze, 0.35), (self.YY >= near[None, :]) * 0.9)

    def pond(self, img, t, year):
        water = (self.YY >= HORIZON) & ~self.ground
        depth = smooth((self.YY - HORIZON) / 26)
        still = 1.0 - 0.9 * year.winter  # the pond freezes in winter
        # the reflection: read the scene above the horizon upside down, wobbling
        wobble = np.sin(self.YY * 0.9 + turns(t, 11)) * (self.YY - HORIZON) * 0.04 * still
        ry = np.clip(2 * HORIZON - self.YY - 1, 0, HORIZON - 1).astype(int)
        rx = np.clip(self.XX + wobble, 0, W - 1).astype(int)
        reflected = img[ry, rx]
        body = mix(np.broadcast_to(WATER[1], img.shape), WATER[0], depth)
        surface = mix(body, reflected, 0.45)
        # bright streaks where the wave crests catch the light
        ox, oy = orbit(t, 1.6)
        crest = value2(self.XX * 0.12 + ox * still, self.YY * 1.1 + oy * still, self.seed + 21)
        glint = smooth((crest - 0.78) / 0.12) * (1 - depth * 0.6)
        surface = blend(surface, hexc("a5ece0"), glint * 0.8)
        # winter ice: pale and patchy where the grain says it froze thicker
        surface = blend(surface, hexc("c9d5e2"), year.winter * (0.45 + 0.4 * self.grain))
        self.stats["sparkles"] = int((glint > 0.5)[water].sum())
        return np.where(water[..., None], surface, img)

    def meadow(self, img, t, w, year, wind):
        shade, lit = season_mix(GRASS, w, 0), season_mix(GRASS, w, 1)
        # blades: noise stretched tall and pushed sideways by the wind
        sway = wind * 1.5 * np.sin(self.XX * 0.3 + turns(t, 8))
        blades = value2((self.XX + sway) * 0.7, self.YY * 0.35, self.seed + 31)
        light = 0.7 * self.grain + 0.3 * blades - 0.25 * smooth((self.YY - 110) / 34)
        grass = mix(np.broadcast_to(shade, img.shape), lit, smooth(light))
        # the tree throws a soft shadow across the grass in leaf
        sx, sy = self.XX - 44, (self.YY - 132) * 2.6
        shadow = smooth(1 - np.hypot(sx, sy) / 36) * (0.25 + 0.4 * year.leafage)
        grass = grass * (1 - shadow[..., None] * 0.6)
        # snow lies first in hollows, then everywhere
        cover = smooth((self.grain - (1 - year.snow * 1.25)) / 0.08)
        grass = blend(grass, SNOW * (1 - shadow[..., None] * 0.15), cover)
        img = np.where(self.ground[..., None], grass, img)
        return self.flowers(img, t, year)

    def flowers(self, img, t, year):
        bloom = (year.spring + year.summer) * (1 - year.snow)
        n = int(70 * bloom)
        colours = (BLOSSOM, hexc("fbe07a"), hexc("ffffff"), hexc("b45a80"))
        for i in range(n):
            x = self.rand[1, i] * W
            y = self.shore[int(x)] + 3 + self.rand[2, i] * (H - self.shore[int(x)] - 4)
            put(img, x, y, colours[i % 4], 0.9)
        self.stats["flowers"] = n
        return img

    def lantern(self, img, t, year):
        x, top = LANTERN
        img[top : top + 26, x] = BARK[0]
        img[top - 3 : top, x - 1 : x + 2] = hexc("333d4a")
        # it is lit when the evenings draw in: a little in autumn, fully in winter
        lit = 0.15 + 0.5 * year.autumn + 0.85 * year.winter
        flicker = 0.9 + 0.1 * np.sin(turns(t, 50)) * np.sin(turns(t, 28))
        glow = np.exp(-np.hypot(self.XX - x, (self.YY - top + 1.5) * 1.2) / 5.0) * lit * flicker
        img[top - 2, x] = mix(hexc("5a3a10"), WARM, lit)
        self.stats["lantern"] = f"{lit:.0%}"
        return add_glow(img, WARM * 0.9, glow)

    def tree(self, img, t, w, year, wind):
        bx, by = BASE

        def bend(x, y):
            # higher up the tree bends further in the wind
            h = np.clip((by - y) / 100.0, 0, 1)
            return x + wind * 4.0 * h * h + np.sin(turns(t, 6) + y * 0.1) * 0.4 * h, y

        x, y = bend(self.wx, self.wy)
        wood = stamp(np.zeros((H, W), bool), x, y, self.wr)  # trunk and every limb
        thick = self.wr > 1.2
        limbs = stamp(np.zeros((H, W), bool), x[thick], y[thick], self.wr[thick])  # these hold snow
        # bark is lit from the left, so the left edge of each limb is paler
        lit_edge = wood & ~np.roll(wood, 1, axis=1)
        bark = mix(
            np.broadcast_to(BARK[0], img.shape),
            np.broadcast_to(BARK[1], img.shape),
            0.25 + 0.5 * lit_edge + 0.2 * self.grain,
        )
        img = np.where(wood[..., None], bark, img)
        ridge = limbs & ~np.roll(limbs, 1, axis=0)
        img = blend(img, SNOW, ridge * year.snow)
        return self.canopy(img, t, w, year, wind, bend)

    def canopy(self, img, t, w, year, wind, bend):
        if year.leafage < 0.02:
            self.stats["leaves"] = 0
            return img
        tx, ty = bend(self.tips[:, 0], self.tips[:, 1])
        field = blob_field((H, W), tx, ty, radius=8.0, squash=1.2)
        ox, oy = orbit(t, 0.6)
        rustle = fbm(self.XX * 0.2 - wind * 0.8 + ox, self.YY * 0.2 + oy, self.seed + 41, 3)
        density = field + (rustle - 0.5) * 0.8
        leaves = (field > 0.05) & (density > 1.0 - 0.85 * year.leafage)
        dark, light = season_mix(LEAF, w, 0), season_mix(LEAF, w, 1)
        tone = smooth(rustle * 1.4 - 0.2 + (60 - self.YY) / 120)
        foliage = mix(np.broadcast_to(dark, img.shape), np.broadcast_to(light, img.shape), tone)
        # spring: blossom gathers on the outer edge of each clump
        edge = smooth((rustle - 0.55) / 0.15) * year.spring
        foliage = blend(foliage, BLOSSOM, edge)
        self.stats["leaves"] = int(leaves.sum())
        return np.where(leaves[..., None], foliage, img)

    def petals(self, img, t, year, wind):
        n = int(50 * year.spring)
        for i in range(n):
            age = (laps(t, 4) + self.rand[5, i]) % 1.0
            x = (self.rand[6, i] * 60 + age * 90 + wind * 10 * age) % W
            y = 20 + age * 110 + np.sin(age * TAU * 3 + i) * 3
            put(img, x, y, BLOSSOM if i % 3 else hexc("fde2ea"))
        self.stats["petals"] = n
        return img

    def falling(self, img, t, year, wind):
        # leaves let go of the tips, flutter down and settle on grass or water
        n = int(60 * year.autumn)
        for i in range(n):
            tip = self.tips[i % len(self.tips)]
            age = (laps(t, 5) + self.rand[7, i]) % 1.0
            x = tip[0] + age * 25 * (0.5 + wind) + np.sin(age * TAU * 2 + i) * 4
            y = min(tip[1] + age * 120, self.shore[int(np.clip(x, 0, W - 1))] + 4 + (i % 9))
            col = hexc(("d25a14", "ee8a22", "f7b843", "a2360e")[i % 4])
            put(img, x, y, col, 1.0 - smooth((age - 0.85) / 0.15))
        self.stats["falling"] = n
        return img

    def fireflies(self, img, t, year):
        n = int(26 * year.summer)
        i = np.arange(n, dtype=F32)
        ox, oy = orbit(t, 0.6)
        xs = 50 + 65 * value2(np.full(n, ox, F32), i * 3.1 + oy, self.seed + 51)
        ys = 88 + 45 * value2(np.full(n, oy, F32), i * 7.7 + ox, self.seed + 52)
        blink = np.maximum(0.0, np.sin(turns(t, 6) * (1 + i % 4) + i)) ** 2
        amount = blob_field((H, W), xs, ys, radius=3.0) ** 2
        amount *= float(blink.mean() * 2.0) if n else 0.0
        self.stats["fireflies"] = n
        return add_glow(img, hexc("dcef8a"), amount)

    def birds(self, img, t, year):
        n = int(4 * (year.spring + year.summer))
        for i in range(n):
            x = ((laps(t, 1 + i % 2) + i * 0.2) % 1.0) * (W + 40) - 20
            y = 18 + i * 6 + np.sin(turns(t, 3) + i) * 3
            flap = 1 if np.sin(turns(t, 34) + i * 2) > 0 else 0
            for dx in (-2, -1, 1, 2):
                put(img, x + dx, y - flap * (abs(dx) == 2), hexc("222a35"))
            put(img, x, y + 1, hexc("222a35"))
        self.stats["birds"] = n
        return img

    def snow(self, img, t, year, wind):
        # flakes drifting down; the near ones are bigger and faster
        n = int(160 * year.winter)
        for i in range(n):
            big = i % 5 == 0
            speed = 5 if big else 2  # whole trips down the screen per year
            x = (self.rand[8, i] * W + wind * 18 + np.sin(turns(t, 5) + i) * 2) % W
            y = (self.rand[9, i] + laps(t, speed)) % 1.0 * H
            put(img, x, y, SNOW, 0.95 if big else 0.7)
            if big:
                put(img, x + 1, y, SNOW, 0.8)
        self.stats["flakes"] = n
        return img

    def rays(self, img, t, year):
        # soft shafts of light from the upper left, strongest in summer
        u = self.XX * 0.85 + self.YY * 0.55
        shafts = smooth((np.sin(u * 0.16 + np.sin(u * 0.05 + turns(t, 1)) * 1.8) - 0.3) / 0.7)
        fade = smooth(1 - self.YY / 110) * smooth(1 - self.XX / 130)
        strength = 0.10 * year.spring + 0.18 * year.summer + 0.06 * year.autumn
        return add_glow(img, C(1.0, 0.92, 0.7), shafts * fade * strength)
