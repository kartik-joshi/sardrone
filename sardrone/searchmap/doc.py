"""The search as one document, and every change the user can make to it.

A document is plain JSON data and is never changed in place: `apply` returns a
new one. Undo is therefore just going back to the previous document, and the
probability map is always computed from the document alone.
"""

import base64
import copy
import json
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from sardrone import coords, filelock
from sardrone.searchmap import formats, prob
from sardrone.searchmap.formats import MapError, number, text
from sardrone.searchmap.rings import CATEGORIES, SOURCES

FORMAT = "sardrone-searchmap"
VERSION = 1
UNDO_STEPS = 200
PIN_KINDS = ("sighting", "clue")
IMAGE_TYPES = {"data:image/png;base64,": b"\x89PNG", "data:image/jpeg;base64,": b"\xff\xd8\xff"}


def new_doc() -> dict:
    return {"format": FORMAT, "version": VERSION, "title": "", "invented": False, "start": None,
            "rings": None, "window_km": None, "block_km2": 0.25, "searches": [], "pins": [],
            "flags": [], "background": None, "next_id": 1}


# ---- checked parts ------------------------------------------------------------


def make_rings(data: dict) -> dict:
    """{"category": id} from the published tables, or {"category": "custom", "km": [...]}."""
    category = CATEGORIES.get(data.get("category"))
    if category:
        source = SOURCES[category.source]
        return {"category": category.id, "label": category.label, "km": list(category.km),
                "citation": f"{source.citation} {category.where}. {source.url}"}
    if data.get("category") != "custom":
        raise MapError("Pick a category, or type your own distances.")
    km = data.get("km")
    if not isinstance(km, list) or len(km) not in (3, 4):
        raise MapError("Type the 25 %, 50 % and 75 % distances (the 95 % one is optional).")
    km = [number(v, 0.05, 200, "A distance in km") for v in km]
    if any(b <= a for a, b in zip(km, km[1:], strict=False)):
        raise MapError("Each distance must be larger than the one before it.")
    note = text(data.get("source_note"), 300)
    return {"category": "custom", "label": text(data.get("label"), 80) or "My own distances",
            "km": km, "source_note": note,
            "citation": "Distances typed by the user. " + (f"Source given: {note}" if note
                                                           else "No source given.")}


def make_search(data: dict, search_id: int) -> dict:
    geometry = formats.search_geometry(data.get("geometry"))
    width = None
    if geometry["type"] == "MultiLineString":
        width = number(data.get("half_width_m"), 1, 1000, "The distance covered on each side (m)")
    # 0 and 1 are refused: a search tells something, and never clears an area.
    return {"id": search_id, "name": text(data.get("name")), "note": text(data.get("note"), 1000),
            "time": text(data.get("time"), 40), "geometry": geometry, "half_width_m": width,
            "pod": number(data.get("pod"), 0.01, 0.99, "The probability of detection (0.01 = 1 %)")}


def place(data: dict) -> list[float]:
    """[longitude, latitude] from typed coordinates (`place`) or from a click (`lat`, `lon`)."""
    if data.get("place") is not None:
        try:
            lat, lon = coords.parse(data["place"])
        except coords.PlaceError as error:
            raise MapError(str(error)) from error
        return [lon, lat]
    return formats.position([data.get("lon"), data.get("lat")])


def make_pin(data: dict, pin_id: int) -> dict:
    if data.get("kind") not in PIN_KINDS:
        raise MapError("A pin is a sighting or a clue.")
    lon, lat = place(data)
    return {"id": pin_id, "kind": data["kind"], "lon": lon, "lat": lat,
            "note": text(data.get("note"), 1000), "time": text(data.get("time"), 40)}


def make_background(data: dict) -> dict:
    name = text(data.get("name"))
    if data.get("kind") == "geojson":
        raw = data.get("data")
        raw = raw if isinstance(raw, str) else json.dumps(raw)
        return {"kind": "geojson", "name": name, "data": formats.background_geojson(raw)}
    if data.get("kind") != "image":
        raise MapError("A background is a GeoJSON file or an image.")
    url = data.get("data_url")
    prefix = next((p for p in IMAGE_TYPES if isinstance(url, str) and url.startswith(p)), None)
    try:
        ok = prefix and base64.b64decode(url[len(prefix):], validate=True).startswith(
            IMAGE_TYPES[prefix])
    except ValueError:
        ok = False
    if not ok:
        raise MapError("The background image must be a PNG or JPEG file.")
    west, south = formats.position([data.get("west"), data.get("south")])
    east, north = formats.position([data.get("east"), data.get("north")])
    if east <= west or north <= south:
        raise MapError("North must be above south, and east right of west.")
    return {"kind": "image", "name": name, "data_url": url,
            "west": west, "south": south, "east": east, "north": north}


# ---- changes ------------------------------------------------------------------


def _flag_keys(flags):
    """One photo can hold several flags at one spot, so equal ones are numbered."""
    seen: dict[tuple, int] = {}
    for f in flags:
        key = tuple(f[k] for k in ("photo", "lon", "lat", "time", "confidence", "position_kind", "review"))
        seen[key] = seen.get(key, 0) + 1
        yield (*key, seen[key])


def apply(doc: dict, op: dict) -> dict:
    """The document after one change. Raises MapError and changes nothing if
    the change is not valid."""
    name = op.get("op")
    new = dict(doc)

    def replace(key, make):
        items = list(doc[key])
        at = next((i for i, item in enumerate(items) if item["id"] == op.get("id")), None)
        if at is None:
            raise MapError("That entry is no longer there.")
        items[at: at + 1] = [make(items[at])] if make else []
        new[key] = items

    if name == "set_start":
        lon, lat = place(op)
        new["start"] = {"lat": lat, "lon": lon}
    elif name == "set_rings":
        new["rings"] = make_rings(op)
    elif name == "set_view":
        if "window_km" in op:
            w = op["window_km"]
            new["window_km"] = None if w is None else number(w, 1, 40, "The map width in km")
        if "block_km2" in op:
            new["block_km2"] = number(op["block_km2"], 0.01, 10, "The area size in km2")
    elif name == "set_title":
        new["title"] = text(op.get("title"))
    elif name == "add_searches":
        items = op.get("searches")
        if not isinstance(items, list) or not items:
            raise MapError("Draw or import an area first.")
        new["searches"] = doc["searches"] + [
            make_search(s, doc["next_id"] + i) for i, s in enumerate(items)]
        new["next_id"] = doc["next_id"] + len(items)
    elif name == "edit_search":
        replace("searches", lambda old: make_search({**old, **op.get("changes", {})}, old["id"]))
    elif name == "delete_search":
        replace("searches", None)
    elif name == "add_pin":
        new["pins"] = doc["pins"] + [make_pin(op, doc["next_id"])]
        new["next_id"] = doc["next_id"] + 1
    elif name == "edit_pin":
        replace("pins", lambda old: make_pin({**old, **op.get("changes", {})}, old["id"]))
    elif name == "delete_pin":
        replace("pins", None)
    elif name == "import_flags":
        fresh, _, review = formats.parse_flags(str(op.get("text", "")))
        # The photo review sends its full list each time, so what it took back goes away here.
        kept = [f for f in doc["flags"] if not review or f["review"] != review]
        merged = dict(zip(_flag_keys(kept), kept, strict=True))
        merged.update(zip(_flag_keys(fresh), fresh, strict=True))  # a re-import updates status
        new["flags"] = list(merged.values())
    elif name == "clear_flags":
        new["flags"] = []
    elif name == "set_background":
        new["background"] = make_background(op["background"]) if op.get("background") else None
    elif name == "new":
        new = new_doc()
    elif name == "demo":
        here = Path(__file__).parent / "demo" / "area.geojson"
        new = new_doc() | {"title": "Invented demo case", "invented": True}
        new["background"] = make_background({
            "kind": "geojson", "name": "invented terrain", "data": here.read_text("utf-8")})
    elif name == "open":
        new = loads(str(op.get("text", "")))
    else:
        raise MapError("Unknown change.")
    return new


# ---- the file -----------------------------------------------------------------


def dumps(doc: dict) -> str:
    return json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=1)


def loads(content: str) -> dict:
    """A saved search. Every part goes through the same checks as user input."""
    data = formats.parse_json(content)
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise MapError("This is not a search saved by this tool.")
    if data.get("version") != VERSION:
        raise MapError(f"This file has version {data.get('version')}; this tool reads {VERSION}.")
    try:
        doc = new_doc() | {"title": text(data["title"]), "invented": data["invented"] is True}
        if data["start"]:
            doc = apply(doc, {"op": "set_start", **data["start"]})
        if data["rings"]:
            doc["rings"] = make_rings(data["rings"])
            if doc["rings"]["km"] != data["rings"]["km"]:
                # The published table changed since: keep the numbers that were used.
                doc["rings"] = make_rings({
                    "category": "custom", "km": data["rings"]["km"],
                    "label": data["rings"]["label"], "source_note": "as stored in the opened file"})
        doc = apply(doc, {"op": "set_view", "window_km": data["window_km"],
                          "block_km2": data["block_km2"]})
        doc["searches"] = [make_search(s, int(s["id"])) for s in data["searches"]]
        doc["pins"] = [make_pin(p, int(p["id"])) for p in data["pins"]]
        doc["flags"] = [formats.photo_flag({
            "geometry": {"type": "Point", "coordinates": [f["lon"], f["lat"]]}, "properties": f})
            for f in data["flags"]]
        if data["background"]:
            doc["background"] = make_background(data["background"])
        ids = [item["id"] for item in doc["searches"] + doc["pins"]]
        if len(set(ids)) != len(ids):
            raise MapError("Two entries in this file have the same number.")
        doc["next_id"] = max([int(data["next_id"]), *(i + 1 for i in ids)])
    except MapError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise MapError("This search file is damaged or incomplete.") from error
    return doc


# ---- the result ---------------------------------------------------------------


@lru_cache(maxsize=256)
def _coverage(grid, frame, geometry_json: str, half_width_m):
    covered = prob.search_coverage(grid, frame, json.loads(geometry_json), half_width_m)
    covered.setflags(write=False)
    return covered


def _reaches_outside(grid, frame, search) -> bool:
    extra = search["half_width_m"] or 0
    parts = search["geometry"]["coordinates"]
    lines = parts if search["half_width_m"] else [r for rings in parts for r in rings]
    return any(np.abs(frame.to_xy(line)).max() + extra > grid.half_m + 1 for line in lines)


def compute(doc: dict):
    """(result for the page, frame, grid, cells), or None while the last known
    point or the distances are missing."""
    if not doc["start"] or not doc["rings"]:
        return None
    frame = prob.Frame(doc["start"]["lat"], doc["start"]["lon"])
    km = tuple(doc["rings"]["km"])
    grid = prob.Grid((doc["window_km"] or prob.auto_width_km(km)) * 1000.0)
    prior, start_outside, beyond = prob.ring_prior(grid, km)
    covers = [_coverage(grid, frame, json.dumps(s["geometry"]), s["half_width_m"])
              for s in doc["searches"]]
    pods = [s["pod"] for s in doc["searches"]]
    cells, outside, missed = prob.update(prior, start_outside, zip(covers, pods, strict=True))
    cell_km2 = (grid.cell_m / 1000) ** 2
    entries = {}
    for s, covered in zip(doc["searches"], covers, strict=True):
        start_chance = float((prior * covered).sum())
        # A cell on the edge is only partly searched, and its covered part
        # keeps 1 - p of its chance, not the cell's average.
        covered_now = cells * covered * (1 - s["pod"]) / (1 - s["pod"] * covered)
        entries[s["id"]] = {
            "km2": float(covered.sum()) * cell_km2, "start_chance": start_chance,
            "chance": float(covered_now.sum()),
            "reaches_outside": _reaches_outside(grid, frame, s),
            "no_effect": start_chance <= 0}
    result = {
        "width_m": grid.width_m, "n": grid.n, "outside": outside, "start_outside": start_outside,
        "beyond": beyond / missed, "on_map": float(cells.sum()), "found_by_now": 1.0 - missed,
        "entries": entries,
        "next": prob.next_areas(grid, cells, prior, missed, doc["block_km2"]),
    }
    for a in result["next"]:  # the middle, so that it can be read out to a team
        lon, lat = frame.to_lonlat(a["x0"] + a["side_m"] / 2, a["y0"] + a["side_m"] / 2)
        a["place"] = coords.describe(lat, lon)
    return result, frame, grid, cells, prior


class Session:
    """One open search with undo and redo, and an optional file it saves to."""

    def __init__(self, path: Path | None = None):
        self.path = path
        # Two programs on one file would undo each other's work. Held until the program ends.
        self.held = path and filelock.hold(
            path.with_name(f".{path.name}.lock"), f"{path} is already open in another search map.")
        self.doc = loads(path.read_text("utf-8")) if path and path.exists() else new_doc()
        self.undo_stack: list[dict] = []
        self.redo_stack: list[dict] = []
        self.saved = self.doc
        self.background_rev = 0

    def _show(self, doc: dict) -> None:
        if self.path:
            write_file(self.path, dumps(doc))  # first: if it fails, nothing changed
            self.saved = doc
        if doc["background"] is not self.doc["background"]:
            self.background_rev += 1
        self.doc = doc

    def apply(self, op: dict) -> None:
        new = apply(self.doc, op)
        compute(new)  # a change that cannot be computed must not get in
        before = self.doc
        if self.path and op.get("op") in ("new", "demo", "open") and before != new_doc():
            # The file is about to hold another search: keep the old one beside it.
            stamp = time.strftime("%Y%m%d-%H%M%S")
            kept = self.path.with_name(f"{self.path.stem}.before-{stamp}{self.path.suffix}")
            write_file(kept, dumps(before))
        self._show(new)
        self.undo_stack = [*self.undo_stack, before][-UNDO_STEPS:]
        self.redo_stack = []

    def undo(self) -> None:
        if self.undo_stack:
            before = self.doc
            self._show(self.undo_stack[-1])
            self.undo_stack.pop()
            self.redo_stack.append(before)

    def redo(self) -> None:
        if self.redo_stack:
            before = self.doc
            self._show(self.redo_stack[-1])
            self.redo_stack.pop()
            self.undo_stack.append(before)

    def state(self) -> dict:
        """Everything the page shows, except the background itself."""
        doc = copy.copy(self.doc)
        background = doc.pop("background")
        computed = compute(self.doc)
        out = {"doc": doc, "result": None, "background_rev": self.background_rev,
               "background_name": background and background["name"],
               "can_undo": bool(self.undo_stack), "can_redo": bool(self.redo_stack),
               "places": {"start": doc["start"] and coords.describe(**doc["start"]),
                          "pins": {p["id"]: coords.describe(p["lat"], p["lon"]) for p in doc["pins"]}},
               "unsaved": self.saved is not self.doc, "file": self.path and str(self.path)}
        if computed:
            result, _, _, cells, prior = computed
            out["result"] = result | {"cells": _pack(cells), "prior": _pack(prior)}
        return out

    def export(self, with_cells: bool) -> dict:
        computed = compute(self.doc)
        if not computed:
            raise MapError("Set the last known point and the category first.")
        result, frame, grid, cells, _ = computed
        return formats.export_geojson(self.doc, result, frame, grid, cells if with_cells else None)


def _pack(a: np.ndarray) -> str:
    return base64.b64encode(a.astype("<f4").tobytes()).decode()


def write_file(path: Path, content: str) -> None:
    """Replace the file in one step, so a crash never leaves half a search."""
    part = path.with_name(path.name + ".part")
    part.unlink(missing_ok=True)
    private = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)  # names and places: for this user only
    with open(private, "w", encoding="utf-8") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)
