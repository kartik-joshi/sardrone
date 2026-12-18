"""Photo review: positions, scanning, decisions and the local server. The detector is a stand-in."""

import http.client
import json
import threading

import pytest
from PIL import Image

from sardrone.photoreview import evaluate, real
from sardrone.photoreview.__main__ import main
from sardrone.photoreview.photo import camera_angles, position, taken_at
from sardrone.photoreview.review import Review, camera_text
from sardrone.photoreview.scan import crop_around, scan
from sardrone.photoreview.server import make_server

GPS = {1: "N", 2: (43.0, 30.0, 36.0), 3: "W", 4: (16.0, 15.0, 0.0)}


def photo(path, gps=GPS, size=(800, 600), orientation=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    if gps:
        exif.get_ifd(0x8825).update(gps)
    exif.get_ifd(0x8769)[36867] = "2026:05:04 10:11:12"
    if orientation:
        exif[0x0112] = orientation
    Image.new("RGB", size, (90, 120, 80)).save(path, exif=exif)
    return path


def detect(image):
    return [(100, 100, 120, 140), (790, 590, 800, 600), (5, 5, 9, 9)], [0.9, 0.6, 0.1]


def run(tmp_path, **kw):
    return scan(tmp_path / "in", tmp_path / "out", detect, cutoff=0.5, detector="fake", log=kw.pop("log", lambda *_: None), **kw)


@pytest.fixture
def review(tmp_path):
    photo(tmp_path / "in" / "a.jpg")
    photo(tmp_path / "in" / "b.jpg", gps=None)
    return run(tmp_path)


def exif_of(path):
    with Image.open(path) as image:
        return image.getexif()


def test_position_and_time(tmp_path):
    exif = exif_of(photo(tmp_path / "a.jpg"))
    assert position(exif) == (43.51, -16.25)
    assert taken_at(exif) == "2026-05-04T10:11:12"


@pytest.mark.parametrize("change", [{1: ""}, {3: ""}, {2: (0.0, 0.0, 0.0), 4: (0.0, 0.0, 0.0)}, {2: (95.0, 0.0, 0.0)}])
def test_a_doubtful_position_is_no_position(tmp_path, change):
    assert position(exif_of(photo(tmp_path / "a.jpg", gps={**GPS, **change}))) is None


@pytest.mark.parametrize("box", [(0, 0, 5, 5), (790, 590, 800, 600), (400, 300, 410, 320), (0, 0, 800, 600)])
def test_crop_is_square_holds_the_box_and_stays_inside(box):
    crop, (x, y, side) = crop_around(Image.new("RGB", (800, 600)), box)
    assert crop.size == (side, side) and x >= 0 and y >= 0 and x + side <= 800 and y + side <= 600
    assert box == (0, 0, 800, 600) or (x <= box[0] and y <= box[1] and box[2] <= x + side and box[3] <= y + side)


def test_scan_flags_above_the_cutoff_and_leaves_the_photos_alone(tmp_path):
    path = photo(tmp_path / "in" / "a.jpg")
    before = path.read_bytes()
    review = run(tmp_path)
    assert [f["confidence"] for f in review.data["flags"]] == [0.9, 0.6]
    assert path.read_bytes() == before and list((tmp_path / "in").iterdir()) == [path]
    assert (tmp_path / "out" / "crops" / "1.jpg").exists() and (tmp_path / "out" / "thumbs" / "0.jpg").exists()


def test_a_turned_photo_is_stored_upright(tmp_path):
    photo(tmp_path / "in" / "a.jpg", orientation=6)
    p = run(tmp_path).data["photos"][0]
    assert (p["width"], p["height"]) == (600, 800)


def test_files_that_were_not_checked_are_named(tmp_path):
    photo(tmp_path / "in" / "b.jpg")
    (tmp_path / "in" / "a.jpg").write_bytes(b"not a photo")
    (tmp_path / "in" / "clip.MP4").write_bytes(b"x")
    lines = []
    review = run(tmp_path, log=lines.append)
    assert review.data["photos"][0]["error"] and review.data["photos"][1]["error"] is None
    assert review.data["not_checked"] == ["clip.MP4"]
    assert "COULD NOT BE CHECKED" in lines[0] and "NOT CHECKED: 1" in lines[-1]


def test_scanning_again_adds_photos_and_keeps_decisions(tmp_path, review):
    review.decide(0, "confirmed")
    photo(tmp_path / "in" / "card2" / "a.jpg")
    again = run(tmp_path)
    assert [p["photo"] for p in again.data["photos"]] == ["a.jpg", "b.jpg", "card2/a.jpg"]
    assert again.data["flags"][0]["status"] == "confirmed" and len(again.data["flags"]) == 6


def test_a_replaced_photo_or_another_cutoff_is_refused(tmp_path, review):
    with pytest.raises(ValueError, match="cutoff"):
        scan(tmp_path / "in", tmp_path / "out", detect, cutoff=0.2, detector="fake")
    photo(tmp_path / "in" / "a.jpg", size=(1600, 1200))
    with pytest.raises(ValueError, match="not the photo scanned before"):
        run(tmp_path)


def test_a_review_folder_among_the_photos_is_refused_before_anything_is_made(tmp_path, capsys):
    photo(tmp_path / "in" / "a.jpg")
    assert main(["scan", str(tmp_path / "in"), "--out", str(tmp_path / "in" / "out")]) == 1
    assert "outside the photo folder" in capsys.readouterr().err and not (tmp_path / "in" / "out").exists()


def test_one_review_is_never_open_twice(review):
    held = Review.hold(review.out)
    with pytest.raises(ValueError, match="already open"):
        Review.hold(review.out)
    held.close()
    Review.hold(review.out).close()


def test_exports(review):
    review.decide(0, "confirmed")  # a.jpg, with a position
    review.decide(1, "unsure")
    review.decide(2, "confirmed")  # b.jpg, without one
    features = review.geojson()["features"]
    assert [f["properties"]["status"] for f in features] == ["confirmed", "unsure"] and "CAMERA" in features[0]["properties"]["title"]
    assert features[0]["geometry"]["coordinates"] == [-16.25, 43.51]
    assert {"photo": "a.jpg", "confidence": 0.9, "status": "confirmed", "time": "2026-05-04T10:11:12",
            "position_kind": "camera"}.items() <= features[0]["properties"].items()  # fmt: skip
    assert len(review.csv().splitlines()) == 5


def test_a_decision_that_could_not_be_saved_is_taken_back(review, monkeypatch):
    def full():
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(review, "save", full)
    with pytest.raises(OSError):
        review.decide(0, "rejected")
    with pytest.raises(OSError):
        review.mark(0, 50, 50)
    assert review.data["flags"][0]["status"] == "unreviewed" and len(review.data["flags"]) == 4 and review.data["log"] == []


@pytest.fixture
def ask(review):
    server = make_server(review, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", server.server_port)
        headers = {k.replace("_", "-"): v for k, v in headers.items()}
        if body is not None:
            headers = {"Content-Type": "application/json", **headers}
        c.request(method, path, None if body is None else json.dumps(body), headers)
        r = c.getresponse()
        return r.status, r.read()

    yield call
    server.shutdown()
    server.server_close()


def test_server_saves_decisions_and_marks(review, ask):
    assert ask("POST", "/decide", {"flag": 0, "status": "confirmed"})[0] == 200
    status, body = ask("POST", "/mark", {"photo": 1, "x": 300, "y": 200})
    assert status == 200 and json.loads(body)["source"] == "person"
    assert ask("POST", "/looked-through", {"photo": 1, "done": True})[0] == 200
    saved = Review.load(review.out).data
    assert saved["flags"][0]["status"] == "confirmed" and saved["flags"][4]["photo"] == 1 and saved["photos"][1]["looked_through"]
    for path in ("/", "/review", "/crop/4", "/thumb/0", "/photo/0", "/people.geojson", "/all-flags.csv"):
        assert ask("GET", path)[0] == 200, path


def test_server_refuses_other_sites_bad_input_and_other_files(ask):
    assert ask("GET", "/review", Host="evil.example")[0] == 403
    assert ask("POST", "/decide", {"flag": 0, "status": "confirmed"}, Content_Type="text/plain")[0] == 403
    for body in ({"flag": 99, "status": "confirmed"}, {"flag": -1, "status": "confirmed"}, {"flag": 0, "status": "x"}, [], {}):
        assert ask("POST", "/decide", body)[0] == 400, body
    for path in ("/photo/-1", "/photo/99", "/photo/../../etc/passwd", "/crop/../review.json", "/nothing"):
        assert ask("GET", path)[0] == 404, path


def test_marks_needs_a_centre_near_the_other_box():
    assert evaluate.marks((10, 10, 20, 20), (12, 12, 22, 22))
    assert not evaluate.marks((10, 10, 20, 20), (100, 100, 110, 110))


def test_photos_of_a_test_flight_are_left_out():
    here, day = (43.0, 17.0), "2018-01-07"
    test = {"place": "GRO", "where": here, "day": day}
    assert real.shares_flight({"place": "GOR", "where": (43.005, 17.0), "day": "2016-01-01"}, test)  # 560 m, another name
    assert not real.shares_flight({"place": "GRO", "where": (43.05, 17.0), "day": day}, test)
    assert real.shares_flight({"place": "X", "where": None, "day": day}, test)
    assert not real.shares_flight({"place": "X", "where": None, "day": "2018-01-08"}, test)
    assert real.shares_flight({"place": "GRO", "where": None, "day": None}, test)


def test_labels_of_a_tile_are_cut_at_its_edge():
    tile = (1000, 0, 2000, 1000)
    assert real.labels_in(tile, [(1100, 100, 1200, 300)]) == [(0.15, 0.2, 0.1, 0.2)]
    assert real.labels_in(tile, [(960, 0, 1060, 100)]) == [(0.03, 0.05, 0.06, 0.1)]  # 60 % inside
    assert real.labels_in(tile, [(930, 0, 1030, 100), (0, 0, 50, 50)]) == []


def test_comparison_gives_both_detectors_the_same_number_of_flags(monkeypatch):
    person, away = (10, 10, 20, 20), (500, 500, 510, 510)
    old = {"a_A_1": {"boxes": [person, away], "scores": [0.9, 0.5]}, "a_B_2": {"boxes": [away], "scores": [0.05]}}
    new = {"a_A_1": {"boxes": [person], "scores": [0.3]}, "a_B_2": {"boxes": [person, away], "scores": [0.2, 0.1]}}
    monkeypatch.setattr(evaluate, "predictions", lambda split, v, device: old if v == "v0" else new)
    monkeypatch.setattr(evaluate, "truth", lambda stem: [person])
    r = real.test("v19", 0.1, "cpu")
    assert (r["flags"], r["cutoff_same_flags"], r["v0_marked"], r["marked"], r["gain"]) == (2, 0.2, 1, 2, 1)


def test_a_photo_that_failed_is_tried_again(tmp_path, review):
    broken = tmp_path / "in" / "a0.jpg"
    broken.write_bytes((tmp_path / "in" / "a.jpg").read_bytes()[:900])  # still being copied from the card
    assert run(tmp_path).data["photos"][2]["error"]
    photo(broken)
    again = run(tmp_path).data
    assert len(again["photos"]) == 3 and again["photos"][2]["error"] is None and [f["photo"] for f in again["flags"][4:]] == [2, 2]


def test_one_failure_of_the_detector_does_not_stop_the_scan(tmp_path):
    photo(tmp_path / "in" / "a.jpg"), photo(tmp_path / "in" / "b.jpg")
    calls = []

    def sometimes(image):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("out of memory")
        return detect(image)

    data = scan(tmp_path / "in", tmp_path / "out", sometimes, cutoff=0.5, detector="fake", log=lambda *_: None).data
    assert data["photos"][0]["error"] == "out of memory" and len(data["flags"]) == 2


def test_damaged_notes_do_not_hide_the_picture(tmp_path, monkeypatch):
    from sardrone.photoreview import scan as module

    def broken(exif):
        raise KeyError("bad tag")

    photo(tmp_path / "in" / "a.jpg")
    monkeypatch.setattr(module, "position", broken)
    data = run(tmp_path).data
    assert data["photos"][0]["error"] is None and data["photos"][0]["latitude"] is None and len(data["flags"]) == 2


def test_same_name_and_size_but_another_photo_is_noticed(tmp_path, review):
    path = tmp_path / "in" / "a.jpg"
    content = bytearray(path.read_bytes())
    content[-10] ^= 1
    path.write_bytes(content)
    with pytest.raises(ValueError, match="not the photo scanned before"):
        run(tmp_path)


def test_camera_direction_comes_from_the_drone(tmp_path):
    path = tmp_path / "a.jpg"
    path.write_bytes(b'x drone-dji:RelativeAltitude="+52.70" drone-dji:GimbalYawDegree="-81.90" drone-dji:GimbalPitchDegree="-49.60"')
    angles = camera_angles(path)
    assert angles == {"height_m": 52.7, "facing_deg": pytest.approx(278.1), "tilt_deg": -49.6}
    assert camera_text(angles) == "Camera looked towards west, 50 degrees below level, 53 m above take-off."
    path.write_bytes(b"nothing")
    assert camera_text(camera_angles(path)) == "Camera direction unknown."


def test_a_damaged_or_older_review_is_refused(review):
    file = review.out / "review.json"
    file.write_text(file.read_text().replace('"version": 2', '"version": 1'))
    with pytest.raises(ValueError, match="another version"):
        Review.load(review.out)
    file.write_text(file.read_text()[:100])
    with pytest.raises(ValueError, match="damaged"):
        Review.load(review.out)


def test_open_says_when_the_photos_are_gone(tmp_path, review, capsys):
    (tmp_path / "in").rename(tmp_path / "moved")
    assert main(["open", str(review.out), "--no-browser"]) == 1
    assert "--photos" in capsys.readouterr().err


def test_an_empty_folder_is_an_error(tmp_path):
    (tmp_path / "in").mkdir()
    with pytest.raises(ValueError, match="no JPEG"):
        run(tmp_path)
    assert not (tmp_path / "out").exists()


def test_positions_are_also_given_as_grid_references(review):
    assert review.for_page()["photos"][0]["mgrs"].startswith("28T") and review.for_page()["photos"][1]["mgrs"] is None
    assert "28T" in review.csv() and review.csv().startswith("\ufeff")


def test_a_second_tab_cannot_overwrite_a_decision(review, ask):
    assert ask("POST", "/decide", {"flag": 0, "status": "confirmed", "seen_as": "unreviewed"})[0] == 200
    status, body = ask("POST", "/decide", {"flag": 0, "status": "rejected", "seen_as": "unreviewed"})
    assert status == 400 and b"another window" in body and review.data["flags"][0]["status"] == "confirmed"


def test_moved_photos_are_found_but_another_flight_is_refused(tmp_path, review):
    (tmp_path / "in").rename(tmp_path / "moved")
    review.use_folder(tmp_path / "moved")
    assert review.path(0).exists()
    photo(tmp_path / "other" / "a.jpg", size=(810, 600))
    with pytest.raises(ValueError, match="not the photo"):
        review.use_folder(tmp_path / "other")


def test_a_level_camera_is_said_to_be_one():
    assert "far away" in camera_text({"tilt_deg": 3.0, "facing_deg": 10.0, "height_m": None})


def test_training_pieces_hold_their_person_and_empty_ones_hold_nobody():
    import random

    from sardrone.photoreview import larger

    people = [(0, 0, 40, 60), (3950, 2900, 4000, 3000), (2000, 1500, 2060, 1580)]
    full, empty = larger.pieces("a", (4000, 3000), people, random.Random(1))
    assert len(full) == 6 and len(empty) > 30
    for k, (_, (x0, y0, x1, y1), labels) in enumerate(full):
        a, b, c, d = people[k // 2]
        assert labels and 0 <= x0 <= a and c <= x1 <= 4000 and 0 <= y0 <= b and d <= y1 <= 3000
        assert (x1 - x0, y1 - y0) == (512, 512)
    for _, t, labels in empty:
        assert not labels and not any(min(c, t[2]) > max(a, t[0]) and min(d, t[3]) > max(b, t[1]) for a, b, c, d in people)


def test_most_people_at_a_share_of_right_flags(monkeypatch):
    from sardrone.photoreview import evaluate, larger

    monkeypatch.setattr(evaluate, "truth", lambda stem: [(0, 0, 10, 10), (100, 0, 110, 10), (200, 0, 210, 10)])
    far = (900, 900, 910, 910)
    pred = {"a": {"boxes": [(0, 0, 10, 10), far, (100, 0, 110, 10), far, far, (200, 0, 210, 10)], "scores": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]}}
    got = larger.at_precision(pred, 0.6)
    assert (got["cutoff"], got["marked"], got["flags"], got["people"]) == (0.7, 2, 3, 3)
    assert larger.at_precision({"a": {"boxes": [far], "scores": [0.9]}})["marked"] == 0


@pytest.mark.parametrize("args, detector, enlarged", [([], "yolo26m", True), (["--detector", "v21", "--cutoff", "0.1613"], "v21", True), (["--detector", "v0", "--cutoff", "0.1241"], "v0", False)])
def test_the_scan_looks_the_way_its_detector_was_tested(tmp_path, monkeypatch, args, detector, enlarged):
    from sardrone.photoreview import scan as module

    seen = []
    monkeypatch.setattr(module, "load_model", lambda name: seen.append(name) or "model")
    monkeypatch.setattr(module, "find_people", lambda model, image, device, view: seen.append(view) or detect(image))
    photo(tmp_path / "in" / "a.jpg")
    assert main(["scan", str(tmp_path / "in"), "--out", str(tmp_path / "out"), "--device", "cpu", *args]) == 0
    data = json.loads((tmp_path / "out" / "review.json").read_text())
    assert seen == [detector, enlarged] and data["detector"] == detector


def test_a_new_computer_is_told_how_to_fetch_the_detector(tmp_path, monkeypatch, capsys):
    from sardrone.photoreview import scan as module

    monkeypatch.setattr(module, "ROOT", tmp_path)
    photo(tmp_path / "in" / "a.jpg")
    assert main(["scan", str(tmp_path / "in"), "--out", str(tmp_path / "out"), "--device", "cpu"]) == 1
    said = capsys.readouterr().err
    assert module.DEFAULT_URL in said and module.DEFAULT_SHA256 in said and str(tmp_path / "runs" / "pretrained" / "yolo26m.pt") in said
    assert not (tmp_path / "runs").exists() and not (tmp_path / "out").exists()  # nothing is fetched or made by itself


def test_wisard_labels_become_pixel_boxes(tmp_path, monkeypatch):
    from sardrone.photoreview import cameras

    monkeypatch.setattr(cameras, "WISARD", tmp_path)
    (tmp_path / "a.txt").write_text("0 0.5 0.25 0.1 0.2\n\n")
    assert [pytest.approx(b) for b in cameras.truth("wisard", "a")] == [(1728, 324, 2112, 756)]
    assert cameras.truth("wisard", "no_label") == []
