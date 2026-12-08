"""What a drone photo says about itself: where and when it was taken."""

from __future__ import annotations

import math
import re
from datetime import datetime
from pathlib import Path

SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
NOT_CHECKED = (".mp4", ".mov", ".avi", ".dng", ".raw", ".heic", ".heif", ".webp", ".rjpeg")
GPS_IFD, EXIF_IFD = 0x8825, 0x8769
TAKEN, OFFSET, CHANGED = 36867, 36881, 306


def find_photos(folder: Path) -> list[Path]:
    """Every photo under `folder`, sorted; hidden files (and a Mac's "._" copies) are skipped."""
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in SUFFIXES and p.is_file()
                  and not any(part.startswith(".") for part in p.relative_to(folder).parts))  # fmt: skip


def find_others(folder: Path) -> list[Path]:
    """Videos, raw and HEIC photos: pictures this tool does NOT look at, so it has to say so."""
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in NOT_CHECKED and p.is_file()
                  and not any(part.startswith(".") for part in p.relative_to(folder).parts))  # fmt: skip


def _degrees(value, ref, positive: str, negative: str) -> float | None:
    try:
        d, m, s = (float(v) for v in value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    ref = ref.decode("ascii", "ignore") if isinstance(ref, bytes) else str(ref or "")
    ref = ref.strip("\x00 ").upper()
    if ref not in (positive, negative):
        return None  # without N/S or E/W the place could be on the wrong side of the world
    degrees = d + m / 60 + s / 3600
    return degrees if ref == positive else -degrees


def position(exif) -> tuple[float, float] | None:
    """(latitude, longitude) of the CAMERA, or None. (0, 0) is what a drone without a GPS fix writes."""
    gps = exif.get_ifd(GPS_IFD)
    lat, lon = _degrees(gps.get(2), gps.get(1), "N", "S"), _degrees(gps.get(4), gps.get(3), "E", "W")
    if lat is None or lon is None or not (abs(lat) <= 90 and abs(lon) <= 180) or (abs(lat) < 1e-6 and abs(lon) < 1e-6):
        return None
    return round(lat, 7), round(lon, 7)


def camera_angles(path: Path) -> dict:
    """What DJI drones add to a photo: height above take-off, where the camera faced and how far it tilted down."""
    with open(path, "rb") as f:
        head = f.read(262_144)
    out = {}
    for key, name, low, high in (("height_m", b"RelativeAltitude", -1000, 10_000), ("facing_deg", b"GimbalYawDegree", -360, 360),
                                 ("tilt_deg", b"GimbalPitchDegree", -180, 180)):  # fmt: skip
        found = re.search(rb"drone-dji:" + name + rb"(?:=\"|>)\s*([+-]?\d+(?:\.\d+)?)", head)
        value = float(found.group(1)) if found else math.nan
        out[key] = value if low <= value <= high else None
    if out["facing_deg"] is not None:
        out["facing_deg"] %= 360
    return out


def taken_at(exif) -> str | None:
    """ISO 8601, with the time zone only if the camera wrote one."""
    sub = exif.get_ifd(EXIF_IFD)
    text = str(sub.get(TAKEN) or exif.get(CHANGED) or "").strip("\x00 ")
    try:
        when = datetime.strptime(text, "%Y:%m:%d %H:%M:%S").isoformat()
    except ValueError:
        return None
    offset = str(sub.get(OFFSET) or "").strip("\x00 ")
    return when + offset if len(offset) == 6 and offset[0] in "+-" else when
