"""The probability maths: distance rings, Bayes updates, where to look next.

Positions are metres (east, north) from the last known point. The map is a
square grid centred on that point. `outside` is the chance that the person is
NOT in any cell: farther than the last published ring, or off the window. It
takes part in every update, so it grows as the map is searched without a find.

    after a search with detection probability p that covers a share c of a
    cell:   cell <- cell * (1 - p * c),   then everything, `outside` included,
    is divided by the new total.

Everything is recomputed from the starting map and the list of searches, so
removing an entry gives back exactly the earlier map.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from sardrone.searchmap.rings import SHARES

CELLS = 200  # per side; even, so the last known point sits on a cell corner
SUBSAMPLES = 10  # per cell side, when a ring edge crosses a cell
AUTO_MAX_KM = 20.0
WGS84_A = 6_378_137.0
WGS84_E2 = 6.694_379_990_14e-3


@dataclass(frozen=True)
class Frame:
    """Flat local map around a point. At 10 km from it and 60 degrees latitude
    the distance error is below 0.3 %, small next to the ring statistics."""

    lat0: float
    lon0: float

    @property
    def scales(self) -> tuple[float, float]:
        """Metres per degree of longitude and of latitude."""
        s = math.sin(math.radians(self.lat0))
        w = math.sqrt(1 - WGS84_E2 * s * s)
        east = WGS84_A / w * math.cos(math.radians(self.lat0))
        north = WGS84_A * (1 - WGS84_E2) / w**3
        return math.radians(east), math.radians(north)

    def to_xy(self, lonlat) -> np.ndarray:
        """GeoJSON order in (longitude, latitude), metres (east, north) out."""
        p = np.asarray(lonlat, dtype=float).reshape(-1, 2)
        kx, ky = self.scales
        dlon = (p[:, 0] - self.lon0 + 180.0) % 360.0 - 180.0
        return np.column_stack([dlon * kx, (p[:, 1] - self.lat0) * ky])

    def to_lonlat(self, x: float, y: float) -> list[float]:
        kx, ky = self.scales
        lon = (self.lon0 + x / kx + 180.0) % 360.0 - 180.0
        return [round(lon, 7), round(self.lat0 + y / ky, 7)]


@dataclass(frozen=True)
class Grid:
    width_m: float
    n: int = CELLS

    @property
    def cell_m(self) -> float:
        return self.width_m / self.n

    @property
    def half_m(self) -> float:
        return self.width_m / 2


def auto_width_km(km: tuple[float, ...]) -> float:
    """A window that holds the last ring, but at most about 20 km across."""
    return min(AUTO_MAX_KM, max(2.0, math.ceil(2.1 * km[-1])))


@lru_cache(maxsize=8)
def ring_prior(grid: Grid, km: tuple[float, ...]) -> tuple[np.ndarray, float, float]:
    """(cells, outside, beyond): the starting map from distance rings.

    Each ring holds its published share, spread evenly over the ring's area.
    cells[row, col] has row 0 in the south and column 0 in the west. `beyond`
    is the part of `outside` that is farther than the last ring: the source
    gives no outer limit for it, so it is not spread on the map.
    """
    shares = np.diff((0.0,) + SHARES[: len(km)])
    edges = np.array((0.0,) + tuple(km)) * 1000.0
    step = grid.cell_m / SUBSAMPLES
    axis = (np.arange(grid.n * SUBSAMPLES) + 0.5) * step - grid.half_m
    r = np.hypot(axis[None, :], axis[:, None])
    cells = np.zeros((grid.n, grid.n))
    for share, inner, outer in zip(shares, edges[:-1], edges[1:], strict=True):
        hit = (r >= inner) & (r < outer)
        if not hit.any():
            if inner >= grid.half_m * math.sqrt(2):
                continue  # the whole ring is off the window
            hit = np.abs(r - (inner + outer) / 2) <= np.abs(r - (inner + outer) / 2).min() + 1e-6
        area = hit.reshape(grid.n, SUBSAMPLES, grid.n, SUBSAMPLES).sum(axis=(1, 3)) * step**2
        if outer <= grid.half_m:
            cells += share * area / area.sum()  # fully on the map: exact share
        else:
            cells += share * area / (math.pi * (outer**2 - inner**2))
    cells.setflags(write=False)
    return cells, max(0.0, 1.0 - float(cells.sum())), 1.0 - SHARES[len(km) - 1]


# ---- which cells a search covered ---------------------------------------------


def _capsule(a, b, radius: float) -> np.ndarray:
    """Outline of everything within `radius` of the segment a-b."""
    angle = math.atan2(b[1] - a[1], b[0] - a[0])
    turn = np.linspace(-math.pi / 2, math.pi / 2, 9)
    end = b + radius * np.column_stack([np.cos(angle + turn), np.sin(angle + turn)])
    start = a - radius * np.column_stack([np.cos(angle + turn), np.sin(angle + turn)])
    return np.vstack([end, start])


def _thin(line: np.ndarray, gap: float) -> np.ndarray:
    """Drop track points closer than `gap` to the last kept one."""
    keep = [0]
    for i in range(1, len(line) - 1):
        if math.dist(line[i], line[keep[-1]]) >= gap:
            keep.append(i)
    return line[keep + [len(line) - 1]]


def coverage(grid: Grid, polygons: list[list[np.ndarray]], rows_per_cell: int = 8) -> np.ndarray:
    """Share of each cell (0..1) inside the union of the polygons.

    A polygon is [outline, hole, hole, ...]. Works along thin horizontal
    strips: where the outline crosses a strip is exact, the strip height is
    the cell divided by `rows_per_cell`.
    """
    h = grid.cell_m / rows_per_cell
    rows = grid.n * rows_per_cell
    spans: dict[int, list[tuple[float, float]]] = {}
    for rings in polygons:
        a = np.vstack(rings)
        b = np.vstack([np.roll(ring, -1, axis=0) for ring in rings])
        first = max(0, math.floor((a[:, 1].min() + grid.half_m) / h))
        last = min(rows - 1, math.floor((a[:, 1].max() + grid.half_m) / h))
        for row in range(first, last + 1):
            y = (row + 0.5) * h - grid.half_m
            cross = (a[:, 1] <= y) != (b[:, 1] <= y)
            p, q = a[cross], b[cross]
            x = np.sort(p[:, 0] + (y - p[:, 1]) * (q[:, 0] - p[:, 0]) / (q[:, 1] - p[:, 1]))
            spans.setdefault(row, []).extend(zip(x[::2], x[1::2], strict=True))
    out = np.zeros((grid.n, grid.n))
    west = np.arange(grid.n) * grid.cell_m - grid.half_m
    for row, intervals in spans.items():
        reach = -math.inf
        for x0, x1 in sorted(intervals):  # merge, so overlaps count once
            x0, reach = max(x0, reach), max(x1, reach)
            if reach > x0:
                part = np.minimum(reach, west + grid.cell_m) - np.maximum(x0, west)
                out[row // rows_per_cell] += np.clip(part, 0, None)
    return np.clip(out / (grid.cell_m * rows_per_cell), 0.0, 1.0)


def search_coverage(grid: Grid, frame: Frame, geometry: dict, half_width_m: float | None):
    """Coverage of a stored search: a MultiPolygon, or a track with a width."""
    if geometry["type"] == "MultiPolygon":
        polygons = [[frame.to_xy(r) for r in rings] for rings in geometry["coordinates"]]
        return coverage(grid, polygons)
    polygons = []
    for line in geometry["coordinates"]:
        points = _thin(frame.to_xy(line), 0.2 * half_width_m)
        polygons += [[_capsule(a, b, half_width_m)]
                     for a, b in zip(points[:-1], points[1:], strict=True)]
    fine = min(64, max(8, math.ceil(4 * grid.cell_m / half_width_m)))
    return coverage(grid, polygons, fine)


# ---- Bayes --------------------------------------------------------------------


def update(prior: np.ndarray, outside: float, searches) -> tuple[np.ndarray, float, float]:
    """(cells, outside, missed) after searches [(coverage, detection
    probability)] that did not find the person, taken as independent.

    `missed` is the total before dividing: the chance, judged from the
    starting map, that all these searches would come back empty-handed."""
    cells = prior.copy()
    for covered, pod in searches:
        cells *= 1.0 - pod * covered
    total = float(cells.sum()) + outside
    return cells / total, outside / total, total


# ---- where next ---------------------------------------------------------------


def next_areas(grid: Grid, cells, prior, missed: float, block_km2: float, count: int = 5):
    """The `count` square blocks with the highest chance, not overlapping.

    Equal blocks (common: a ring is flat) are ordered by distance from the
    last known point. `detection` is how well the block was searched already:
    the share of its starting chance that the searches would have found.
    Looks at chance per area ONLY: no terrain, access, hazard or travel time.
    """
    k = min(grid.n, max(1, round(math.sqrt(block_km2) * 1000 / grid.cell_m)))

    def block_sums(a):
        s = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        return s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]

    chance, before = block_sums(cells), block_sums(prior)
    if chance.max() <= 0:
        return []
    side = k * grid.cell_m
    corner = np.arange(chance.shape[0]) * grid.cell_m - grid.half_m
    distance = np.hypot(corner[None, :] + side / 2, corner[:, None] + side / 2)
    rank = np.round(chance / chance.max(), 6)
    found = []
    for _ in range(count):
        best = rank.max()
        if best <= 0:
            break
        row, col = np.unravel_index(
            np.argmin(np.where(rank == best, np.round(distance, 3), np.inf)), rank.shape)
        km2 = (side / 1000) ** 2
        found.append({
            "x0": float(corner[col]), "y0": float(corner[row]), "side_m": side,
            "km2": km2, "chance": float(chance[row, col]),
            "per_km2": float(chance[row, col]) / km2,
            "distance_m": float(distance[row, col]),
            "detection": max(0.0, 1.0 - float(chance[row, col] * missed / before[row, col])),
            "equal_to_first": bool(best == 1.0),
        })
        rank[max(0, row - k + 1): row + k, max(0, col - k + 1): col + k] = 0
    return found
