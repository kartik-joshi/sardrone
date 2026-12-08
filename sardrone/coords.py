"""Coordinates the way teams say them: decimal degrees, degrees and minutes, UTM, MGRS / USNG.

Everything is WGS84. Text that could mean two places is refused, never guessed.
"""

import math
import re

A, F, K0 = 6_378_137.0, 1 / 298.257223563, 0.9996
N = F / (2 - F)
RADIUS = A / (1 + N) * (1 + N**2 / 4 + N**4 / 64)
ALPHA = (N / 2 - 2 * N**2 / 3 + 5 * N**3 / 16, 13 * N**2 / 48 - 3 * N**3 / 5, 61 * N**3 / 240)
BETA = (N / 2 - 2 * N**2 / 3 + 37 * N**3 / 96, N**2 / 48 + N**3 / 15, 17 * N**3 / 480)
DELTA = (2 * N - 2 * N**2 / 3 - 2 * N**3, 7 * N**2 / 3 - 8 * N**3 / 5, 56 * N**3 / 15)
BANDS = "CDEFGHJKLMNPQRSTUVWX"  # 8 degrees each from 80 south; X is 12
COLUMNS = ("STUVWXYZ", "ABCDEFGH", "JKLMNPQR")  # by zone % 3
ROWS = "ABCDEFGHJKLMNPQRSTUV"


class PlaceError(ValueError):
    """What was typed is not one clear position. The text can be shown to the user."""


HELP = ("Type a position such as 43.4107, 17.7271 or 43 24.642 N 17 43.626 E or "
        "33T YJ 20799 10036 (MGRS / USNG) or 33T 720799 4810036 (UTM).")


def _zone(lat: float, lon: float) -> int:
    zone = int((lon + 180) % 360 // 6) + 1
    if 56 <= lat < 64 and 3 <= lon < 12:
        return 32  # Norway
    if lat >= 72 and 0 <= lon < 42:
        return 31 if lon < 9 else 33 if lon < 21 else 35 if lon < 33 else 37  # Svalbard
    return zone


def _band(lat: float) -> str:
    return BANDS[min(19, int((lat + 80) // 8))]


def to_utm(lat: float, lon: float) -> tuple[int, str, float, float]:
    """(zone, band letter, easting, northing)."""
    zone = _zone(lat, lon)
    phi = math.radians(lat)
    lam = math.radians((lon - (6 * zone - 183) + 180) % 360 - 180)
    c = 2 * math.sqrt(N) / (1 + N)
    t = math.sinh(math.atanh(math.sin(phi)) - c * math.atanh(c * math.sin(phi)))
    xi, eta = math.atan2(t, math.cos(lam)), math.asinh(math.sin(lam) / math.hypot(t, math.cos(lam)))
    e = eta + sum(a * math.cos(2 * j * xi) * math.sinh(2 * j * eta) for j, a in enumerate(ALPHA, 1))
    n = xi + sum(a * math.sin(2 * j * xi) * math.cosh(2 * j * eta) for j, a in enumerate(ALPHA, 1))
    return zone, _band(lat), 500_000 + K0 * RADIUS * e, K0 * RADIUS * n + (1e7 if lat < 0 else 0)


def from_utm(zone: int, band: str, easting: float, northing: float) -> tuple[float, float]:
    """(latitude, longitude). Refused unless the latitude lies in the band: that
    catches a letter meant as north or south, such as "S" for the southern half."""
    if not (1 <= zone <= 60 and 100_000 <= easting < 900_000 and 0 <= northing <= 1e7):
        raise PlaceError("This UTM position does not exist. Check the zone and the numbers.")
    xi = (northing - (1e7 if band < "N" else 0)) / (K0 * RADIUS)
    eta = (easting - 500_000) / (K0 * RADIUS)
    x = xi - sum(b * math.sin(2 * j * xi) * math.cosh(2 * j * eta) for j, b in enumerate(BETA, 1))
    e = eta - sum(b * math.cos(2 * j * xi) * math.sinh(2 * j * eta) for j, b in enumerate(BETA, 1))
    chi = math.asin(math.sin(x) / math.cosh(e))
    lat = math.degrees(chi + sum(d * math.sin(2 * j * chi) for j, d in enumerate(DELTA, 1)))
    lon = 6 * zone - 183 + math.degrees(math.atan2(math.sinh(e), math.cos(x)))
    south = -80 + 8 * BANDS.index(band)
    if not south - 0.02 <= lat <= south + (12 if band == "X" else 8) + 0.02:
        raise PlaceError(f"These numbers do not fit the letter {band}. It must be the MGRS band "
                       "letter (for example 33T), not N or S for north or south.")
    return lat, (lon + 180) % 360 - 180


def to_mgrs(lat: float, lon: float) -> str:
    zone, band, e, n = to_utm(lat, lon)
    e, n = int(e), int(n)  # cut off, not rounded: the rule for grid references
    column = COLUMNS[zone % 3][e // 100_000 - 1]
    row = ROWS[(n // 100_000 + (5 if zone % 2 == 0 else 0)) % 20]
    return f"{zone}{band} {column}{row} {e % 100_000:05d} {n % 100_000:05d}"


def from_mgrs(zone: int, band: str, square: str, digits: str) -> tuple[float, float]:
    if len(digits) % 2 or not 6 <= len(digits) <= 10:
        raise PlaceError("A grid reference needs 6, 8 or 10 digits after the two letters.")
    half = len(digits) // 2
    size = 10 ** (5 - half)
    if square[0] not in COLUMNS[zone % 3] or square[1] not in ROWS:
        raise PlaceError(f"The square {square} does not exist in zone {zone}.")
    e = (COLUMNS[zone % 3].index(square[0]) + 1) * 100_000 + (int(digits[:half]) + 0.5) * size
    n = ((ROWS.index(square[1]) - (5 if zone % 2 == 0 else 0)) % 20) * 100_000 + (int(digits[half:]) + 0.5) * size
    for lift in range(5):  # the row letters repeat every 2000 km; only one fits the band
        try:
            return from_utm(zone, band, e, n + lift * 2_000_000)
        except PlaceError:
            continue
    raise PlaceError(f"The square {square} does not exist in {zone}{band}.")


def _angle(numbers: list[str], what: str, most: float) -> float:
    if not 1 <= len(numbers) <= 3 or any("." in v for v in numbers[:-1]):
        raise PlaceError(HELP)
    values = [float(v) for v in numbers]
    if any(v >= 60 for v in values[1:]):
        raise PlaceError(f"The {what} has 60 or more minutes or seconds.")
    total = sum(v / 60**i for i, v in enumerate(values))
    if total > most:
        raise PlaceError(f"The {what} must be at most {most:g} degrees.")
    return total


def parse(content) -> tuple[float, float]:
    """(latitude, longitude) from what somebody typed or pasted."""
    s = str(content or "").strip().upper()[:100]
    if grid := re.fullmatch(r"(\d{1,2}) *([C-HJ-NP-X]) *([A-HJ-NP-Z]{2}) *(\d+) *(\d*)", s):
        zone, band, square, a, b = grid.groups()
        if b and len(a) != len(b):
            raise PlaceError("The two halves of a grid reference need the same number of digits.")
        if not 1 <= int(zone) <= 60:
            raise PlaceError("The UTM zone must be between 1 and 60.")
        return _in_range(*from_mgrs(int(zone), band, square, a + b))
    number = r"(\d{6}(?:\.\d+)?) *(?:M? *E)?[ ,]+(\d{1,8}(?:\.\d+)?) *(?:M? *N)?"
    if utm := re.fullmatch(r"(\d{1,2}) *([C-HJ-NP-X])[ ,]+" + number, s):
        zone, band, e, n = utm.groups()
        return _in_range(*from_utm(int(zone), band, float(e), float(n)))
    if re.fullmatch(r"[-+]?\d+(\.\d+)?\s*°?\s*[,; ]\s*[-+]?\d+(\.\d+)?\s*°?", s):
        lat, lon = (float(v) for v in re.findall(r"[-+]?\d+(?:\.\d+)?", s))
        return _in_range(lat, lon)
    plain = re.sub(r"[°º'’′\"”″,;:]", " ", s)
    part = r"((?:\d+(?:\.\d+)?\s+){0,2}\d+(?:\.\d+)?)"
    after = re.fullmatch(rf"\s*{part}\s*([NS])\s*{part}\s*([EW])\s*", plain)
    before = re.fullmatch(rf"\s*([NS])\s*{part}\s*([EW])\s*{part}\s*", plain)
    if not after and not before:
        raise PlaceError(HELP)
    a, ns, b, ew = after.groups() if after else [before.group(i) for i in (2, 1, 4, 3)]
    lat, lon = _angle(a.split(), "latitude", 90), _angle(b.split(), "longitude", 180)
    return _in_range(-lat if ns == "S" else lat, -lon if ew == "W" else lon)


def _in_range(lat: float, lon: float) -> tuple[float, float]:
    if abs(lat) > 80 or abs(lon) > 180:
        raise PlaceError("Latitude must be between -80 and 80 and come first, longitude between "
                       "-180 and 180.")
    return round(lat, 7), round(lon, 7)


def describe(lat: float, lon: float) -> dict:
    """The same point in three notations, to read out or to check."""
    def minutes(v, plus, minus):
        total = round(abs(v) * 60_000)  # thousandths of a minute, so 59.9996 becomes the next degree
        return f"{total // 60_000}° {total % 60_000 / 1000:06.3f}' {plus if v >= 0 else minus}"

    return {"degrees": f"{lat:.6f}, {lon:.6f}", "mgrs": to_mgrs(lat, lon),
            "minutes": f"{minutes(lat, 'N', 'S')}, {minutes(lon, 'E', 'W')}"}
