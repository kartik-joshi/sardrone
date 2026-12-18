"""Reading and writing map files: GeoJSON and GPX in, GeoJSON out.

Imported files are untrusted: every coordinate is checked, sizes are capped,
and only the known text fields are kept.
"""

import json
import math
import xml.etree.ElementTree as ET

from sardrone.searchmap.rings import SHARES

MAX_POINTS = 200_000
FLAG_STATUS = ("confirmed", "unsure", "rejected", "unreviewed")
FLAG_POSITION = ("camera", "ground")


# What our own export holds besides searched areas. Read back as searches, a suggestion
# would count as searched and lower the chance where nobody has been.
NOT_SEARCHED = ("last_known_point", "distance_ring", "suggested_area", "chance_block", "sighting",
                "clue", "photo_flag")


class MapError(ValueError):
    """A problem to tell the user about, in plain words."""


def number(value, low: float, high: float, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MapError(f"{what} must be a number.")
    if not math.isfinite(value) or not low <= value <= high:
        raise MapError(f"{what} must be between {low:g} and {high:g}.")
    return float(value)


def text(value, limit: int = 200) -> str:
    return "" if value is None else str(value).strip()[:limit]


def position(value) -> list[float]:
    """A GeoJSON position [longitude, latitude], extra values dropped."""
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        raise MapError("A position must be [longitude, latitude].")
    return [number(value[0], -180, 180, "Longitude"), number(value[1], -80, 80, "Latitude")]


def _line(value) -> list[list[float]]:
    if not isinstance(value, (list, tuple)):
        raise MapError("A line must be a list of positions.")
    points = [position(p) for p in value]
    return [p for i, p in enumerate(points) if i == 0 or p != points[i - 1]]


def _ring(value) -> list[list[float]]:
    points = _line(value)
    if len(points) > 1 and points[0] == points[-1]:
        points.pop()
    area = 0.0
    if points:  # relative to the first corner, so small areas keep precision
        x0, y0 = points[0]
        for a, b in zip(points, points[1:] + points[:1], strict=True):
            area += (a[0] - x0) * (b[1] - y0) - (b[0] - x0) * (a[1] - y0)
    if len(points) < 3 or abs(area) < 1e-13:
        raise MapError("An area needs at least three corners that enclose some ground.")
    return points + [points[0]]


def search_geometry(geometry) -> dict:
    """Any GeoJSON area or line as a checked MultiPolygon or MultiLineString."""
    kind = geometry.get("type") if isinstance(geometry, dict) else None
    raw = geometry.get("coordinates") if kind else None
    if kind in ("Polygon", "LineString"):
        raw, kind = [raw], "Multi" + kind
    if kind not in ("MultiPolygon", "MultiLineString") or not isinstance(raw, list) or not raw:
        raise MapError("A searched area must be a polygon or a line.")
    if kind == "MultiPolygon":
        if not all(isinstance(p, list) and p for p in raw):
            raise MapError("This polygon is empty.")
        parts = [[_ring(r) for r in rings] for rings in raw]
        points = sum(len(r) for rings in parts for r in rings)
    else:
        parts = [line for line in map(_line, raw) if len(line) > 1]
        if not parts:
            raise MapError("This line has fewer than two different points.")
        points = sum(map(len, parts))
    if points > MAX_POINTS:
        raise MapError(f"This shape has {points} points; the limit is {MAX_POINTS}.")
    return {"type": kind, "coordinates": parts}


def parse_json(content: str):
    def no_constant(name):
        raise MapError(f"The file holds {name}, which is not a number.")

    try:
        return json.loads(content, parse_constant=no_constant)
    except MapError:
        raise
    except (ValueError, RecursionError) as error:
        raise MapError("This is not a readable JSON file.") from error


def features(data) -> list[dict]:
    """The features of any GeoJSON object."""
    kind = data.get("type") if isinstance(data, dict) else None
    if kind == "FeatureCollection" and isinstance(data.get("features"), list):
        return [f for f in data["features"] if isinstance(f, dict)]
    if kind == "Feature":
        return [data]
    if kind in ("Polygon", "MultiPolygon", "LineString", "MultiLineString", "Point"):
        return [{"type": "Feature", "properties": {}, "geometry": data}]
    raise MapError("This is not a GeoJSON file.")


def properties(feature: dict) -> dict:
    found = feature.get("properties")
    return found if isinstance(found, dict) else {}


def parse_shapes(name: str, content: str) -> dict:
    """Searched areas and tracks in a GeoJSON or GPX file.

    Returns {"shapes": [{name, geometry}], "skipped": n}.
    """
    if content.lstrip("﻿ \r\n\t").startswith("<") or name.lower().endswith(".gpx"):
        found, skipped = _gpx_lines(content)
    else:
        found, skipped = [], 0
        for feature in features(parse_json(content)):
            p = properties(feature)
            if p.get("kind") in NOT_SEARCHED:
                skipped += 1
                continue
            try:
                geometry = search_geometry(feature.get("geometry"))
            except MapError:
                skipped += 1
                continue
            found.append({"name": text(p.get("name") or p.get("title")), "geometry": geometry})
    if not found:
        raise MapError("No area or track was found in this file.")
    return {"shapes": found, "skipped": skipped}


def _gpx_lines(content: str):
    if "<!DOCTYPE" in content or "<!ENTITY" in content:
        raise MapError("This GPX file holds a document type, which is not accepted.")
    try:
        root = ET.fromstring(content.lstrip("﻿ \r\n\t").encode())
    except ET.ParseError as error:
        raise MapError("This is not a readable GPX file.") from error

    def local(element):
        return element.tag.rsplit("}", 1)[-1]

    def points(parent, tag):
        out = []
        for p in parent:
            if local(p) == tag:
                try:
                    out.append([float(p.get("lon")), float(p.get("lat"))])
                except (TypeError, ValueError) as error:
                    raise MapError("A GPX point has no readable position.") from error
        return out

    found, skipped = [], 0
    for item in root:
        if local(item) == "trk":
            lines = [points(seg, "trkpt") for seg in item if local(seg) == "trkseg"]
        elif local(item) == "rte":
            lines = [points(item, "rtept")]
        else:
            skipped += local(item) == "wpt"
            continue
        label = next((text(c.text) for c in item if local(c) == "name"), "")
        try:
            geometry = search_geometry({"type": "MultiLineString", "coordinates": lines})
        except MapError:
            skipped += 1
            continue
        found.append({"name": label, "geometry": geometry})
    return found, skipped


def photo_flag(feature: dict) -> dict:
    """One flag from the photo-review demo, checked."""
    p, geometry = properties(feature), feature.get("geometry")
    if not isinstance(geometry, dict) or geometry.get("type") != "Point":
        raise MapError("no position")
    lon, lat = position(geometry.get("coordinates"))
    if p.get("status") not in FLAG_STATUS:
        raise MapError("unknown status")
    if p.get("position_kind") not in FLAG_POSITION:
        raise MapError("unknown position_kind")
    confidence = p.get("confidence")
    if confidence is not None:
        confidence = number(confidence, 0, 1, "confidence")
    return {
        "lon": lon, "lat": lat, "photo": text(p.get("photo"), 500), "confidence": confidence,
        "status": p["status"], "time": text(p.get("time"), 40) or None,
        "position_kind": p["position_kind"], "camera": text(p.get("camera"), 200),
        "review": text(p.get("review"), 64),
    }


def parse_flags(content: str) -> tuple[list[dict], dict[str, int], str]:
    """(flags, {reason: how many were skipped}, the review they come from or "")."""
    flags, skipped = [], {}
    data = parse_json(content)
    review = text(data.get("review"), 64) if isinstance(data, dict) else ""
    for feature in features(data):
        try:
            flags.append(photo_flag(feature) | {"review": review})
        except MapError as error:
            skipped[str(error)] = skipped.get(str(error), 0) + 1
    if not flags and (skipped or not review):  # a review may have taken back its last flag
        why = "; ".join(f"{n} with {reason}" for reason, n in skipped.items())
        raise MapError("No photo flag could be read from this file" + (f": {why}." if why else "."))
    return flags, skipped, review


def background_geojson(content: str) -> dict:
    """Lines, areas and named points to draw behind the map."""
    kept = []
    for feature in features(parse_json(content)):
        p, geometry = properties(feature), feature.get("geometry")
        try:
            if isinstance(geometry, dict) and geometry.get("type") == "Point":
                clean = {"type": "Point", "coordinates": position(geometry.get("coordinates"))}
            else:
                clean = search_geometry(geometry)
        except MapError:
            continue
        kept.append({"type": "Feature", "geometry": clean, "properties": {
            "name": text(p.get("name") or p.get("title"), 80), "kind": text(p.get("kind"), 20)}})
    if not kept:
        raise MapError("No line, area or point was found in this file.")
    return {"type": "FeatureCollection", "features": kept}


# ---- export -------------------------------------------------------------------


def export_geojson(doc: dict, result: dict, frame, grid, cells) -> dict:
    """The search as GeoJSON. `title`, `description` and the simplestyle names
    (stroke, fill, marker-color) are what mapping tools commonly read; `kind`
    says what each feature is."""
    out = []

    def add(geometry_type, coordinates, kind, title, description="", **extra):
        out.append({"type": "Feature",
                    "geometry": {"type": geometry_type, "coordinates": coordinates},
                    "properties": {"kind": kind, "title": title, "description": description,
                                   **extra}})

    def box(x0, y0, x1, y1):
        return [[frame.to_lonlat(x, y)
                 for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))]]

    start, rings = doc["start"], doc["rings"]
    prefix = "INVENTED DEMO. " if doc["invented"] else ""
    add("Point", [start["lon"], start["lat"]], "last_known_point", "Last known point",
        f"{prefix}Prototype planning support, not a search result. Chance that the person is "
        f"not on this map: {result['outside']:.1%}. Rings: {rings['label']}. {rings['citation']}",
        outside_chance=result["outside"])
    for share, km in zip(SHARES, rings["km"], strict=False):
        circle = [frame.to_lonlat(km * 1000 * math.cos(math.radians(a)),
                                  km * 1000 * math.sin(math.radians(a))) for a in range(0, 360, 5)]
        add("LineString", circle + circle[:1], "distance_ring", f"{share:.0%} within {km:g} km",
            rings["citation"], stroke="#666666", share=share, km=km)
    for s in doc["searches"]:
        extra = {"half_width_m": s["half_width_m"]} if s["half_width_m"] else {}
        add(s["geometry"]["type"], s["geometry"]["coordinates"], "searched_area",
            s["name"] or "Searched area",
            f"Searched, not cleared. Probability of detection {s['pod']:.0%}. {s['note']}".strip(),
            stroke="#191919", pod=s["pod"], time=s["time"], **extra)
    for i, a in enumerate(result["next"], 1):
        add("Polygon", box(a["x0"], a["y0"], a["x0"] + a["side_m"], a["y0"] + a["side_m"]),
            "suggested_area", f"Suggestion {i}",
            f"{a['chance']:.1%} chance in {a['km2']:.2f} km2 ({a['per_km2']:.1%} per km2). Chance "
            f"per area only: terrain, access and hazards are not considered. Middle: {a['place']['mgrs']}.",
            stroke="#f47230", chance=a["chance"], chance_per_km2=a["per_km2"])
    for p in doc["pins"]:
        add("Point", [p["lon"], p["lat"]], p["kind"], p["kind"].capitalize(), p["note"],
            time=p["time"])
    for f in doc["flags"]:
        where = ("Position of the CAMERA, not of the person." if f["position_kind"] == "camera"
                 else "Estimated position on the ground.")
        add("Point", [f["lon"], f["lat"]], "photo_flag", f"Photo flag ({f['status']})", where,
            **{k: f[k] for k in ("photo", "confidence", "status", "time", "position_kind")})
    if cells is not None:  # blocks of 10 x 10 cells, or the file gets huge
        k = 10
        sums = cells.reshape(grid.n // k, k, grid.n // k, k).sum(axis=(1, 3))
        side = k * grid.cell_m
        for row in range(sums.shape[0]):
            for col in range(sums.shape[1]):
                chance = float(sums[row, col])
                if chance > 0:
                    x, y = col * side - grid.half_m, row * side - grid.half_m
                    add("Polygon", box(x, y, x + side, y + side), "chance_block",
                        f"{chance:.2%}", "", chance=chance,
                        chance_per_km2=chance / (side / 1000) ** 2)
    return {"type": "FeatureCollection", "features": out}
