"""Measured maps of the lakeside meadow: rows of digits, one digit for each patch of dots.

Each map was read from the original, patch by patch, and is smoothed between patches when
the scene looks it up.
"""

from __future__ import annotations

import numpy as np

# fmt: off
# when the shade leaves each 4x4 patch of the meadow (rows 121-164, columns 0-119) as the
# leaves fall: 0 = by 8.5 s, or never in shade ... 9 = at 13 s, the last to go
SHADE_ORDER = (
    "000000000000000000455543223300",
    "000000000000344457866654554323",
    "000000000004566777788777665333",
    "000000003456678888888887765402",
    "000000023345678888777776651000",
    "000000002346777887765555500000",
    "334300002456788887764331000000",
    "345520002356778776655210000000",
    "023540002344544666554420000000",
    "344000000000003345543333000000",
    "230000000000000135554334200000",
)
# how brightly the winter snow lies in each 5x5 patch of the meadow (rows 116-165, columns
# 0-134): 0 = in blue shadow ... 9 = white
DRIFT_LEVELS = (
    "666666555666655455445644555",
    "567766555566777777776665665",
    "777777777777777555677656646",
    "777777777777777777776446767",
    "777777766677777777776546777",
    "566654544456677654454445676",
    "555532222334466543222223456",
    "555432222334556543211111233",
    "555433222334555542111111233",
    "554433223334555531111111223",
)
# when the snow settles on each 5x5 patch of the meadow (rows 116-165, columns 0-134), from
# 0 = first to 9 = last; the scene's SETTLE gives the seconds
SNOW_ARRIVES = (
    "666766555667999887877777655",
    "656775555567898778665566655",
    "986676655678998877666566555",
    "997995555567798888887665544",
    "877655555555677787777765544",
    "876655445567677788978767554",
    "887676667688888888899877766",
    "887766666778888888899998666",
    "887766667778888888998877766",
    "887766667778888889988877766",
)
# ...and when it melts there in spring, from 0 = first to 9 = last; the scene's THAW gives
# the seconds
SNOW_MELTS = (
    "666666666654434445445555666",
    "666667677664444444667666666",
    "666667767665654444666666676",
    "566677777666664344444667777",
    "456777777666665444445567777",
    "445566777655454443344465677",
    "344556665543344443333444566",
    "445556655544444444333334665",
    "444556655544444444333445566",
    "444556655544444443334455556",
)
# fmt: on


def digits(rows: tuple[str, ...]) -> np.ndarray:
    """A map's rows of digits as a float32 table, one value per patch."""
    if not rows or len({len(row) for row in rows}) != 1:
        raise ValueError("a map needs rows of equal length")
    if not all(row.isdigit() and row.isascii() for row in rows):
        raise ValueError("a map holds only the digits 0-9")
    return np.array([[int(c) for c in row] for row in rows], np.float32)
