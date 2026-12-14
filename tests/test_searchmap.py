"""The search map: probability maths, the document, file formats, the server."""

import http.client
import json
import math
import os
import re
import threading
import urllib.parse
from pathlib import Path

import numpy as np
import pytest

from sardrone import coords
from sardrone.searchmap import doc as docs
from sardrone.searchmap import fetch_background, formats, prob, rings
from sardrone.searchmap.formats import MapError
from sardrone.searchmap.prob import Frame, Grid
from sardrone.searchmap.server import make_server

PACKAGE = Path(docs.__file__).parent
LAT, LON = 45.0, -140.0  # open ocean: an invented case
FRAME = Frame(LAT, LON)
HIKER = rings.CATEGORIES["au-hiker"].km


def box(x0, y0, x1, y1):
    """A GeoJSON rectangle, corners in metres from the last known point."""
    corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))
    return {"type": "Polygon", "coordinates": [[FRAME.to_lonlat(x, y) for x, y in corners]]}


def session(category="au-hiker", **op):
    s = docs.Session()
    s.apply({"op": "set_start", "lat": LAT, "lon": LON})
    s.apply({"op": "set_rings", "category": category, **op})
    return s


def add(s, geometry, pod=0.5, **extra):
    s.apply({"op": "add_searches", "searches": [{"geometry": geometry, "pod": pod, **extra}]})


def result(s):
    return docs.compute(s.doc)[0]


def cells(s):
    return docs.compute(s.doc)[3]


# ---- distance rings ------------------------------------------------------------


@pytest.mark.parametrize("category", rings.CATEGORIES.values(), ids=lambda c: c.id)
def test_published_rows_are_usable_and_cited(category):
    assert list(category.km) == sorted(set(category.km)) and category.km[0] > 0
    assert category.cases >= rings.MIN_CASES
    source = rings.SOURCES[category.source]
    assert category.where and source.citation and source.url.startswith("https://")


@pytest.mark.parametrize("category", rings.CATEGORIES.values(), ids=lambda c: c.id)
def test_start_map_sums_to_one_with_outside(category):
    grid = Grid(prob.auto_width_km(category.km) * 1000)
    assert grid.width_m <= 20_000
    start, outside, beyond = prob.ring_prior(grid, category.km)
    assert start.sum() + outside == pytest.approx(1.0, abs=1e-12)
    assert (start >= 0).all()
    assert outside >= beyond - 1e-12 and beyond == pytest.approx(0.05)


def test_each_ring_on_the_map_holds_its_published_share():
    grid = Grid(20_000.0)
    start, outside, _ = prob.ring_prior(grid, HIKER)
    centre = (np.arange(grid.n) + 0.5) * grid.cell_m - grid.half_m
    r = np.hypot(centre[None, :], centre[:, None])
    for km, share in zip(HIKER[:3], (0.25, 0.5, 0.75), strict=True):
        assert start[r < km * 1000].sum() == pytest.approx(share, abs=0.01)
    # The 75-95 % ring reaches 17.4 km, so most of it is off a 20 km window.
    area = 20.0**2 - math.pi * 8.1**2
    ring = math.pi * (17.4**2 - 8.1**2)
    assert outside == pytest.approx(0.05 + 0.20 * (1 - area / ring), abs=1e-3)


def test_wider_window_leaves_less_outside():
    assert prob.ring_prior(Grid(40_000.0), HIKER)[1] == pytest.approx(0.05, abs=1e-9)


def test_tiny_first_ring_does_not_vanish():
    start, outside, _ = prob.ring_prior(Grid(40_000.0), (0.05, 0.051, 3.0))
    assert start.sum() == pytest.approx(0.75) and outside == pytest.approx(0.25)


def test_typed_distances_without_the_95_percent_one():
    s = session("custom", km=[1, 2, 3])
    assert result(s)["outside"] == pytest.approx(0.25)
    assert "typed by the user" in s.doc["rings"]["citation"]


@pytest.mark.parametrize("km", [[1, 2], [2, 1, 3], [1, 1, 2], [0, 1, 2], [1, 2, "3"], None,
                                [1, 2, float("nan")]])
def test_bad_typed_distances_are_refused(km):
    with pytest.raises(MapError):
        docs.make_rings({"category": "custom", "km": km})


# ---- coverage ------------------------------------------------------------------


def test_coverage_is_the_covered_share_of_each_cell():
    grid = Grid(2000.0)  # 10 m cells
    covered = prob.coverage(grid, [[np.array([[0, 0], [25, 0], [25, 20], [0, 20.0]])]])
    half = grid.n // 2
    assert covered[half, half: half + 4] == pytest.approx([1, 1, 0.5, 0])
    assert covered.sum() * grid.cell_m**2 == pytest.approx(25 * 20)


def test_holes_are_left_out_and_overlaps_count_once():
    grid = Grid(2000.0)

    def square(a, b):
        return np.array([[a, a], [b, a], [b, b], [a, b]], dtype=float)

    holed = prob.coverage(grid, [[square(0, 100), square(20, 60)]])
    assert holed.sum() * 100 == pytest.approx(100**2 - 40**2)
    twice = prob.coverage(grid, [[square(0, 100)], [square(50, 150)]])
    assert twice.sum() * 100 == pytest.approx(2 * 100**2 - 50**2)
    assert twice.max() <= 1


@pytest.mark.parametrize("end", [(3000, 0), (0, 3000), (2000, 2000)])
def test_narrow_track_covers_its_strip(end):
    line = {"type": "MultiLineString",
            "coordinates": [[FRAME.to_lonlat(13, 7), FRAME.to_lonlat(13 + end[0], 7 + end[1])]]}
    covered = prob.search_coverage(Grid(20_000.0), FRAME, line, 15.0)
    expected = math.hypot(*end) * 30 + math.pi * 15**2
    assert covered.sum() * 100**2 == pytest.approx(expected, rel=0.04)


# ---- Bayes ---------------------------------------------------------------------


def test_search_multiplies_by_one_minus_p_before_renormalising():
    s = session()
    before, outside = cells(s), result(s)["outside"]
    add(s, box(0, 0, 1000, 1000), pod=0.6)  # exactly 10 x 10 cells of 100 m
    after, r = cells(s), result(s)
    mask = np.zeros_like(before, dtype=bool)
    mask[100:110, 100:110] = True
    total = 1 - 0.6 * before[mask].sum()
    assert after[mask] == pytest.approx(before[mask] * 0.4 / total, rel=1e-4)
    assert after[~mask] == pytest.approx(before[~mask] / total, rel=1e-4)
    assert r["outside"] == pytest.approx(outside / total, rel=1e-4)
    assert r["outside"] > outside and after[mask].sum() < before[mask].sum()
    assert after.sum() + r["outside"] == pytest.approx(1.0, abs=1e-12)
    assert r["found_by_now"] == pytest.approx(1 - total, rel=1e-4)


def test_chance_shown_for_an_entry_is_exact_when_its_edge_cuts_cells():
    s = session()
    add(s, box(33, 41, 1077, 862), pod=0.7)
    entry = result(s)["entries"][1]
    start = entry["start_chance"]
    assert entry["km2"] == pytest.approx(1.044 * 0.821, rel=1e-2)
    assert entry["chance"] == pytest.approx(start * 0.3 / (1 - 0.7 * start))


def test_many_searches_still_sum_to_one_and_push_the_chance_outside():
    s = session("au-child")
    for _ in range(12):
        add(s, box(-6000, -6000, 6000, 6000), pod=0.9)
    r = result(s)
    assert cells(s).sum() + r["outside"] == pytest.approx(1.0, abs=1e-12)
    assert r["outside"] > 0.999


def test_order_of_searches_does_not_matter():
    a, b = session(), session()
    shapes = [(box(0, 0, 1500, 900), 0.3), (box(-800, -500, 700, 400), 0.7)]
    for geometry, pod in shapes:
        add(a, geometry, pod)
    for geometry, pod in reversed(shapes):
        add(b, geometry, pod)
    assert cells(a) == pytest.approx(cells(b), abs=1e-15)


def test_search_beyond_the_rings_changes_nothing_and_says_so():
    s = session("au-child")
    before = cells(s)
    add(s, box(20_000, 20_000, 21_000, 21_000))
    entry = result(s)["entries"][1]
    assert entry["no_effect"] and entry["reaches_outside"]
    assert np.array_equal(before, cells(s))


@pytest.mark.parametrize("pod", [0, 1, 1.5, -0.2, None, "0.5", True, float("nan")])
def test_detection_of_zero_or_certainty_is_refused(pod):
    s = session()
    with pytest.raises(MapError):
        add(s, box(0, 0, 500, 500), pod=pod)
    assert s.doc["searches"] == []


# ---- undo, edit, delete --------------------------------------------------------


def test_undo_restores_the_map_exactly_and_redo_repeats_it():
    s = session()
    add(s, box(0, 0, 1234, 777), 0.35)
    doc, before = docs.dumps(s.doc), cells(s)
    add(s, box(-500, -500, 900, 600), 0.8)
    after = cells(s)
    s.undo()
    assert docs.dumps(s.doc) == doc and np.array_equal(cells(s), before)
    s.redo()
    assert np.array_equal(cells(s), after)


def test_deleting_or_editing_an_old_entry_equals_never_having_made_it():
    s, clean = session(), session()
    add(s, box(0, 0, 1000, 1000), 0.9)
    add(s, box(500, 0, 2000, 1000), 0.4)
    add(clean, box(500, 0, 2000, 1000), 0.4)
    s.apply({"op": "delete_search", "id": 1})
    assert np.array_equal(cells(s), cells(clean))
    s.apply({"op": "edit_search", "id": 2, "changes": {"pod": 0.7, "name": "Team B"}})
    assert s.doc["searches"][0]["pod"] == 0.7 and s.doc["searches"][0]["name"] == "Team B"
    s.undo()
    assert np.array_equal(cells(s), cells(clean))


def test_a_refused_change_leaves_no_trace():
    s = session()
    doc, steps = s.doc, len(s.undo_stack)
    for op in ({"op": "set_start", "lat": 95, "lon": 0}, {"op": "edit_search", "id": 9},
               {"op": "nonsense"}, {"op": "add_searches", "searches": []}):
        with pytest.raises(MapError):
            s.apply(op)
    assert s.doc is doc and len(s.undo_stack) == steps


# ---- where next ----------------------------------------------------------------


def test_next_areas_are_apart_highest_first_and_avoid_the_searched_one():
    s = session()
    first = result(s)["next"]
    assert len(first) == 5 and all(a["equal_to_first"] for a in first)  # the inner ring is flat
    add(s, box(-600, -600, 600, 600), 0.8)
    areas = result(s)["next"]
    assert all(a["chance"] >= b["chance"] * (1 - 1e-5)
               for a, b in zip(areas, areas[1:], strict=False))
    for i, a in enumerate(areas):
        assert a["detection"] < 0.2
        assert a["per_km2"] == pytest.approx(a["chance"] / a["km2"])
        for b in areas[i + 1:]:
            apart = max(abs(a["x0"] - b["x0"]), abs(a["y0"] - b["y0"]))
            assert apart >= a["side_m"] - 1e-6


def test_block_remembers_how_well_it_was_searched():
    s = session()
    add(s, box(-10_500, -10_500, 10_500, 10_500), 0.5)
    add(s, box(-10_500, -10_500, 10_500, 10_500), 0.5)
    assert result(s)["next"][0]["detection"] == pytest.approx(0.75, abs=1e-6)


# ---- pins and photo flags ------------------------------------------------------


def flag(status="confirmed", kind="camera", lon=LON, lat=LAT, **extra):
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {"photo": "a.jpg", "confidence": 0.5, "status": status, "time": None,
                           "position_kind": kind, **extra}}


def collection(*items):
    return json.dumps({"type": "FeatureCollection", "features": list(items)})


def test_pins_and_flags_never_change_the_probabilities():
    s = session()
    before = cells(s)
    s.apply({"op": "add_pin", "kind": "sighting", "lat": LAT, "lon": LON, "note": "seen"})
    s.apply({"op": "import_flags", "text": collection(flag(), flag(kind="ground", lat=45.01))})
    assert len(s.doc["flags"]) == 2 and np.array_equal(before, cells(s))


def test_importing_the_same_flags_again_updates_their_status():
    s = session()
    two = [flag("unreviewed"), flag("unreviewed")]  # two detections in one photo
    s.apply({"op": "import_flags", "text": collection(*two)})
    s.apply({"op": "import_flags", "text": collection(flag("confirmed"), flag("rejected"))})
    assert [f["status"] for f in s.doc["flags"]] == ["confirmed", "rejected"]


def test_unreadable_flags_are_counted_not_guessed():
    no_position = flag() | {"geometry": None}
    flags, skipped, _ = formats.parse_flags(collection(
        flag(), no_position, flag(status="maybe"), flag(kind="drone")))
    assert len(flags) == 1
    assert skipped == {"no position": 1, "unknown status": 1, "unknown position_kind": 1}
    with pytest.raises(MapError):
        formats.parse_flags(collection(no_position))


# ---- files ---------------------------------------------------------------------


def full_session():
    s = docs.Session()
    s.apply({"op": "demo"})
    s.apply({"op": "set_start", "lat": LAT, "lon": LON})
    s.apply({"op": "set_rings", "category": "no-dementia"})
    s.apply({"op": "set_view", "window_km": 12, "block_km2": 0.5})
    for name in ("searched_area.geojson", "team_track.gpx"):
        content = (PACKAGE / "demo" / name).read_text("utf-8")
        for shape in formats.parse_shapes(name, content)["shapes"]:
            add(s, shape["geometry"], 0.4, half_width_m=25, name=shape["name"], note="é ü 山")
    s.apply({"op": "add_pin", "kind": "clue", "lat": 45.01, "lon": LON, "note": "glove"})
    s.apply({"op": "import_flags",
             "text": (PACKAGE / "demo" / "photo_flags.geojson").read_text("utf-8")})
    return s


def test_save_and_reopen_round_trips(tmp_path):
    s = full_session()
    again = docs.loads(docs.dumps(s.doc))
    assert again == s.doc
    assert np.array_equal(docs.compute(again)[3], cells(s))
    path = tmp_path / "search.json"
    docs.write_file(path, docs.dumps(s.doc))
    assert docs.Session(path).doc == s.doc


def test_file_option_saves_every_change(tmp_path):
    path = tmp_path / "search.json"
    s = docs.Session(path)
    s.apply({"op": "set_start", "lat": LAT, "lon": LON})
    assert docs.loads(path.read_text("utf-8")) == s.doc
    s.undo()
    assert docs.loads(path.read_text("utf-8")) == docs.new_doc()
    assert {p.name for p in tmp_path.iterdir()} == {"search.json", ".search.json.lock"}


def test_starting_anew_keeps_the_old_search_beside_the_file(tmp_path):
    s = docs.Session(tmp_path / "search.json")
    s.apply({"op": "set_start", "lat": LAT, "lon": LON})
    old = s.doc
    s.apply({"op": "new"})
    (kept,) = tmp_path.glob("search.before-*.json")
    assert docs.loads(kept.read_text("utf-8")) == old


def test_changed_table_does_not_silently_change_an_old_search():
    data = json.loads(docs.dumps(session().doc))
    data["rings"]["km"] = [1.0, 2.0, 3.0, 4.0]
    opened = docs.loads(json.dumps(data))["rings"]
    assert opened["km"] == [1.0, 2.0, 3.0, 4.0] and opened["category"] == "custom"
    assert "Twardy" not in opened["citation"]


@pytest.mark.parametrize("damage", [
    lambda d: d.pop("searches"), lambda d: d.update(version=99), lambda d: d.update(format="x"),
    lambda d: d["searches"][0].update(pod=1.0), lambda d: d.update(start={"lat": 1}),
    lambda d: d["searches"][0].update(geometry=None), lambda d: d.update(pins=[{"id": "x"}]),
])
def test_damaged_files_are_refused(damage):
    data = json.loads(docs.dumps(full_session().doc))
    damage(data)
    with pytest.raises(MapError):
        docs.loads(json.dumps(data))


def test_opening_a_file_can_be_undone():
    s = session()
    doc = s.doc
    s.apply({"op": "open", "text": docs.dumps(full_session().doc)})
    s.undo()
    assert s.doc is doc


def test_export_is_geojson_that_keeps_outside_and_never_says_cleared():
    s = full_session()
    data = json.loads(json.dumps(s.export(True), allow_nan=False))
    by_kind = {}
    for f in data["features"]:
        by_kind.setdefault(f["properties"]["kind"], []).append(f)
    r = result(s)
    start = by_kind["last_known_point"][0]["properties"]
    blocks = sum(f["properties"]["chance"] for f in by_kind["chance_block"])
    assert blocks + start["outside_chance"] == pytest.approx(1.0)
    assert "INVENTED" in start["description"] and "Lie, O." in start["description"]
    assert len(by_kind["distance_ring"]) == 4 and len(by_kind["photo_flag"]) == 4
    assert len(by_kind["suggested_area"]) == len(r["next"])
    assert all("not cleared" in f["properties"]["description"] for f in by_kind["searched_area"])
    camera = [f for f in by_kind["photo_flag"] if f["properties"]["position_kind"] == "camera"]
    assert all("not of the person" in f["properties"]["description"] for f in camera)
    for f in by_kind["suggested_area"] + by_kind["chance_block"]:
        ring = f["geometry"]["coordinates"][0]
        assert ring[0] == ring[-1] and len(ring) == 5


def test_exported_search_can_be_imported_again():
    s = full_session()
    found = [f for f in s.export(False)["features"] if f["properties"]["kind"] == "searched_area"]
    shapes = formats.parse_shapes("x.geojson", collection(*found))["shapes"]
    assert [x["geometry"] for x in shapes] == [x["geometry"] for x in s.doc["searches"]]


def test_gpx_tracks_routes_and_waypoints():
    gpx = """<?xml version="1.0"?><gpx xmlns="http://www.topografix.com/GPX/1/1">
      <wpt lat="45" lon="-140"/><trk><name>T1</name>
      <trkseg><trkpt lat="45" lon="-140"/><trkpt lat="45.01" lon="-140"/></trkseg>
      <trkseg><trkpt lat="45.02" lon="-140"/><trkpt lat="45.03" lon="-140"/></trkseg></trk>
      <rte><rtept lat="45" lon="-140"/><rtept lat="45" lon="-140.1"/></rte></gpx>"""
    out = formats.parse_shapes("team.gpx", gpx)
    assert [s["name"] for s in out["shapes"]] == ["T1", ""] and out["skipped"] == 1
    assert len(out["shapes"][0]["geometry"]["coordinates"]) == 2


@pytest.mark.parametrize("name, content", [
    ("a.gpx", "<gpx><trk>"), ("a.gpx", '<!DOCTYPE x [<!ENTITY a "b">]><gpx/>'), ("a.json", "{"),
    ("a.json", '{"type": "FeatureCollection", "features": []}'), ("a.json", "[1]"),
    ("a.json", '{"type":"LineString","coordinates":[[NaN,1],[2,2]]}'),
    ("a.json", '{"type":"Polygon","coordinates":[[[0,0],[1,1],[2,2],[0,0]]]}'),
])
def test_unusable_imports_give_a_plain_message(name, content):
    with pytest.raises(MapError):
        formats.parse_shapes(name, content)


def test_background_image_must_really_be_an_image():
    where = {"kind": "image", "north": 45.1, "south": 44.9, "west": -140.1, "east": -139.9}
    with pytest.raises(MapError):
        docs.make_background(where | {"data_url": "data:image/svg+xml;base64,PHN2Zz4="})
    with pytest.raises(MapError):
        docs.make_background(where | {"data_url": "data:image/png;base64,PHN2Zz4="})
    ok = where | {"data_url": "data:image/png;base64,iVBORw0KGgo="}
    assert docs.make_background(ok)["west"] == -140.1


def test_flat_map_matches_known_degree_lengths_and_crosses_the_date_line():
    # WGS-84 at the equator: 111.320 km per degree of longitude, 110.574 of latitude.
    assert Frame(0, 0).scales == pytest.approx((111_320, 110_574), abs=1)
    x, _ = Frame(0, 179.99).to_xy([-179.99, 0])[0]
    assert x == pytest.approx(0.02 * 111_320, rel=1e-4)


# ---- fetching a background ahead of time ---------------------------------------


def test_fetch_asks_for_the_right_square_in_the_image_s_own_shape():
    edges, address = fetch_background.plan(38.52, -78.435, 20)
    corners = Frame(38.52, -78.435).to_xy([[edges["west"], edges["south"]],
                                           [edges["east"], edges["north"]]])
    assert corners.ravel() == pytest.approx([-10_000, -10_000, 10_000, 10_000], abs=0.1)
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(address).query)
    width, height = map(int, query["size"][0].split(","))
    degrees = (edges["east"] - edges["west"]) / (edges["north"] - edges["south"])
    assert width <= 4096 and width / height == pytest.approx(degrees, rel=1e-3)
    assert query["imageSR"] == ["4326"]  # plain degrees, as the page draws it


def test_fetched_background_opens_as_a_search_with_credit(monkeypatch, tmp_path):
    out = tmp_path / "area.json"
    monkeypatch.setattr(fetch_background, "download", lambda address: b"\xff\xd8\xff picture")
    command = ["x", "38.52, -78.435", "--out", str(out), "--yes"]
    monkeypatch.setattr("sys.argv", command)
    fetch_background.main()
    doc = docs.loads(out.read_text("utf-8"))
    assert "USGS" in doc["background"]["name"] and doc["start"] is None
    with pytest.raises(SystemExit):  # never writes over a file
        fetch_background.main()


def test_an_answer_that_is_not_an_image_is_refused():
    edges, _ = fetch_background.plan(38.52, -78.435, 20)
    with pytest.raises(MapError):
        fetch_background.background_doc(b"<html>Service down</html>", edges, "")


def test_the_map_itself_never_loads_the_downloader():
    for path in PACKAGE.glob("*.py"):
        if path.name != "fetch_background.py":
            content = path.read_text("utf-8")
            assert "fetch_background" not in content and "urllib.request" not in content


# ---- the server ----------------------------------------------------------------


@pytest.fixture
def ask():
    server = make_server(docs.Session())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def send(method, path, data=None, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        body = None if data is None else json.dumps(data)
        defaults = {"Content-Type": "application/json"} if body else {}
        connection.request(method, path, body, defaults | headers)
        response = connection.getresponse()
        content = response.read()
        connection.close()
        return response, content

    send.server = server
    yield send
    server.shutdown()
    server.server_close()


def test_server_listens_on_this_computer_only(ask):
    assert ask.server.server_address[0] == "127.0.0.1"
    assert ask("GET", "/")[0].status == 200
    assert ask("GET", "/api/state", Host="evil.example")[0].status == 403
    assert ask("POST", "/api/undo", {}, Origin="http://evil.example")[0].status == 403
    assert ask("POST", "/api/undo", {}, **{"Content-Type": "text/plain"})[0].status == 400
    assert ask("GET", "/../doc.py")[0].status == 400


def test_server_walk_through(ask):
    for op in ({"op": "demo"}, {"op": "set_start", "lat": LAT, "lon": LON},
               {"op": "set_rings", "category": "au-child"},
               {"op": "add_searches", "searches": [{"geometry": box(0, 0, 900, 900), "pod": 0.3}]}):
        response, content = ask("POST", "/api/op", op)
        assert response.status == 200
    state = json.loads(content)
    assert state["result"]["on_map"] + state["result"]["outside"] == pytest.approx(1.0)
    assert state["unsaved"] and "background" not in state["doc"]
    response, saved = ask("GET", "/api/save")
    assert "attachment" in response.getheader("Content-Disposition")
    assert docs.loads(saved.decode())["searches"][0]["pod"] == 0.3
    assert ask("GET", "/api/export?cells=1")[0].status == 200
    response, content = ask("POST", "/api/op", {"op": "set_start", "lat": 91, "lon": 0})
    assert response.status == 400 and "Latitude" in json.loads(content)["error"]


def test_page_asks_nothing_from_the_internet(ask):
    policy = ask("GET", "/")[0].getheader("Content-Security-Policy")
    assert "default-src 'none'" in policy and "http" not in policy
    for name in ("index.html", "app.js", "style.css"):
        content = (PACKAGE / "static" / name).read_text("utf-8")
        urls = set(re.findall(r"(?:https?:)?//[\w.-]+\.\w+", content))
        assert not urls, f"{name} names {urls}"


def test_page_says_prototype_and_never_cleared():
    page = (PACKAGE / "static" / "index.html").read_text("utf-8")
    assert "Prototype" in page and "never “cleared”" in page


# ---- added in review ----------------------------------------------------------


def from_review(*items, review="r1"):
    return json.dumps({"type": "FeatureCollection", "review": review, "features": list(items)})


def test_a_flag_taken_back_in_the_photo_review_leaves_the_map():
    s = session()
    s.apply({"op": "import_flags", "text": from_review(flag(), flag(status="unsure", photo="b.jpg"))})
    s.apply({"op": "import_flags", "text": from_review(flag(photo="other.jpg"), review="r2")})
    s.apply({"op": "import_flags", "text": from_review(flag())})
    assert len(s.doc["flags"]) == 2 and docs.loads(docs.dumps(s.doc)) == s.doc
    s.apply({"op": "import_flags", "text": from_review()})
    assert [f["review"] for f in s.doc["flags"]] == ["r2"]


def test_our_own_suggestions_never_come_back_as_searched_areas():
    s = session()
    add(s, box(0, 0, 500, 500))
    shapes = formats.parse_shapes("x.geojson", json.dumps(s.export(True)))["shapes"]
    assert len(shapes) == 1


def test_one_file_is_never_open_twice(tmp_path):
    first = docs.Session(tmp_path / "a.json")
    with pytest.raises(ValueError, match="already open"):
        docs.Session(tmp_path / "a.json")
    first.held.close()
    docs.Session(tmp_path / "a.json").held.close()


def test_utm_and_mgrs_of_a_known_place():
    zone, band, e, n = coords.to_utm(43.642567, -79.387139)  # CN Tower, the example on Wikipedia's UTM page
    assert (zone, band, int(e), int(n)) == (17, "T", 630084, 4833438)
    assert coords.to_mgrs(43.642567, -79.387139) == "17T PJ 30084 33438"


@pytest.mark.parametrize("lat, lon", [(60.4, 5.3), (78.2, 15.6), (-33.86, 151.2), (0.001, 0.001), (-0.001, -0.001), (71.99, 179.999), (-79.9, -180)])
def test_every_notation_leads_back_to_the_same_place(lat, lon):
    for text in coords.describe(lat, lon).values():
        a, b = coords.parse(text)
        assert abs(a - lat) < 2e-5 and abs((b - lon + 180) % 360 - 180) * math.cos(math.radians(lat)) < 2e-5, text


@pytest.mark.parametrize("text", ["43.4107, 17.7271", "43 24.642 N 17 43.626 E", "N43 24.642 E17 43.626", "43°24'38.52\"N, 17°43'37.56\"E"])
def test_degrees_as_people_write_them(text):
    assert coords.parse(text) == pytest.approx((43.4107, 17.7271), abs=1e-6)


@pytest.mark.parametrize("text", ["", "hello", "43,5 17,2", "95 17", "17.7", "43 75 N 17 1 E", "55 S 334000 6250000", "33T YJ 208 1", "61T YJ 20877 10270",
                                  "33T AA 20877 10270", "43 24.6 N 17 43.6 N", "43.5.1 N 17 E", None, 5])  # fmt: skip
def test_a_position_that_is_unclear_is_refused(text):
    with pytest.raises(coords.PlaceError):
        coords.parse(text)
    with pytest.raises(MapError):
        session().apply({"op": "set_start", "place": text if text is not None else ""})


def test_start_and_pins_can_be_typed_and_suggestions_can_be_read_out():
    s = session()
    s.apply({"op": "set_start", "place": "43 24.642 N 17 43.626 E"})
    assert s.doc["start"] == {"lat": 43.4107, "lon": 17.7271}
    s.apply({"op": "add_pin", "kind": "sighting", "place": "43.42, 17.73"})
    s.apply({"op": "edit_pin", "id": s.doc["pins"][0]["id"], "changes": {"place": "43.43, 17.73"}})
    state = s.state()
    assert s.doc["pins"][0]["lat"] == 43.43 and "place" not in s.doc["pins"][0]
    assert state["places"]["start"]["mgrs"].startswith("33T") and all("mgrs" in a["place"] for a in state["result"]["next"])


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such file modes")
def test_saved_searches_are_for_this_user_only(tmp_path):
    s = docs.Session(tmp_path / "a.json")
    s.apply({"op": "set_title", "title": "x"})
    assert (tmp_path / "a.json").stat().st_mode & 0o077 == 0
