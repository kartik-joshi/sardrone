"""Planting people in photos: the cut, the paste, and how a planted person is judged."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from sardrone.planted import pilot, plant  # noqa: E402


def field(value=90, size=300, seed=0):
    noise = np.random.default_rng(seed).normal(0, 6, (size, size, 3))
    return np.clip(value + noise, 0, 255).astype(np.uint8)


def with_person(size=300):
    image = field(size=size)
    cv2.ellipse(image, (150, 150), (14, 34), 0, 0, 360, (30, 40, 220), -1)
    return image, (136.0, 116.0, 164.0, 184.0)


def test_the_cut_follows_the_outline_and_not_the_box():
    image, box = with_person()
    piece = plant.cut_out(image, box)
    solid = piece["mask"] > 0.5
    assert solid.sum() == pytest.approx(np.pi * 14 * 34, rel=0.12)
    x0, y0, *_ = (int(v) for v in piece["box"])
    assert piece["mask"][y0 + 1, x0 + 1] < 0.1  # the corner of the box is ground


def test_people_cut_by_the_photos_edge_or_too_small_are_refused():
    image, _ = with_person()
    assert plant.cut_out(image, (0, 100, 30, 180)) is None
    assert plant.cut_out(image, (100, 100, 104, 140)) is None


def test_planting_changes_only_the_person_and_not_the_original():
    image, box = with_person()
    piece, tile = plant.cut_out(image, box), field(90, 400, seed=1)
    before = tile.copy()
    out, (x0, y0, x1, y1) = plant.plant(tile, piece, (200, 220))
    assert (tile == before).all()
    assert ((x0 + x1) / 2, (y0 + y1) / 2) == pytest.approx((200, 220), abs=2)
    changed = np.abs(out.astype(int) - tile).max(2) > 2
    ys, xs = np.nonzero(changed)
    assert xs.min() >= x0 - 4 and xs.max() <= x1 + 4 and ys.min() >= y0 - 4 and ys.max() <= y1 + 4
    assert out[220, 200, 2] > 180  # the red person is there


def test_scale_flip_and_the_edge_of_the_tile():
    image, box = with_person()
    piece, tile = plant.cut_out(image, box), field(90, 400, seed=1)
    _, (x0, y0, x1, y1) = plant.plant(tile, piece, (200, 200), scale=0.5, flip=True)
    assert (x1 - x0, y1 - y0) == pytest.approx((14, 34), abs=1.5)
    _, (x0, y0, x1, y1) = plant.plant(tile, piece, (0, 399))
    assert x0 >= 0 and y1 <= 400


def test_the_person_gets_the_light_of_the_new_place():
    image, box = with_person()
    piece = plant.cut_out(image, box)
    dark, _ = plant.plant(field(45, 400), piece, (200, 200))
    light, _ = plant.plant(field(130, 400), piece, (200, 200))
    assert dark[200, 200].sum() < light[200, 200].sum()


def test_a_piece_holds_its_person_wherever_they_are():
    rng = np.random.default_rng(0)
    for centre in [(5, 5), (3995, 2990), (2000, 1500), (700, 200)]:
        for _ in range(20):
            x, y = pilot.piece_around((3000, 4000, 3), centre, rng)
            assert 0 <= x <= 4000 - pilot.SIDE and 0 <= y <= 3000 - pilot.SIDE
            assert x <= centre[0] <= x + pilot.SIDE and y <= centre[1] <= y + pilot.SIDE


def test_donors_come_without_the_other_persons_in_the_box(tmp_path):
    image, box = with_person()
    path = tmp_path / "a.png"
    cv2.imwrite(str(path), image)
    overlapping = (150.0, 150.0, 180.0, 200.0)
    rng = np.random.default_rng(0)
    assert len(pilot.donors({path: [box]}, 1, rng)) == 1
    assert pilot.donors({path: [box, overlapping]}, 2, rng) == []


def test_the_cut_off_allows_the_agreed_number_of_wrong_flags():
    from sardrone.planted.transplant import cutoff, found

    plain = [[0.9, 0.1], [0.5], [], [0.3]]  # four empty pieces
    cut = cutoff(plain, 0.25)  # one wrong flag allowed
    assert 0.5 < cut < 0.9
    assert cutoff(plain, 5) == 0.0
    rows = [{"kind": "plain"}] * 4 + [{"kind": "real"}] * 3
    hits = found([*plain, 0.95, 0.5, 0.0], rows)
    assert list(hits) == [1, 0, 0]
    assert list(found([[], [], [], [], 0.02, 0.0, 0.5], rows)) == [1, 0, 1]  # no box is never a find


def test_the_interval_of_a_difference_holds_it():
    from sardrone.planted.transplant import difference

    rng = np.random.default_rng(1)
    a, b = [rng.random(400) < 0.8 for _ in range(3)], [rng.random(400) < 0.5 for _ in range(3)]
    middle, low, high = difference([x.astype(float) for x in a], [x.astype(float) for x in b])
    assert low < middle < high and middle == pytest.approx(30, abs=6) and low > 15
    same = difference([x.astype(float) for x in a], [x.astype(float) for x in a])
    assert same[0] == 0 and same[1] <= 0 <= same[2]


def test_empty_spots_hold_no_part_of_a_person(tmp_path):
    from sardrone.planted.transplant import empty_spot

    path = tmp_path / "a.png"
    cv2.imwrite(str(path), field(size=600))
    person, rng = (280.0, 280.0, 320.0, 320.0), np.random.default_rng(0)
    for _ in range(30):
        _, x, y, _ = empty_spot({path: [person]}, 200, rng)
        assert x + 200 <= 280 or x >= 320 or y + 200 <= 280 or y >= 320


def test_the_shift_estimate_cancels_what_planting_does():
    """If planted people are always found half as often (in odds) as real ones, the bias drops out."""
    from sardrone.planted.flights import expit, logit

    n = 10_000
    real_home, real_new, bias = logit(0.8 * n, n), logit(0.6 * n, n), -0.7
    planted_home, planted_new = expit(real_home + bias), expit(real_new + bias)
    estimate = expit(real_home + logit(planted_new * n, n) - logit(planted_home * n, n))
    assert estimate == pytest.approx(0.6, abs=0.001)


def test_a_batch_the_library_gave_up_on_is_done_again_one_by_one():
    from ultralytics.utils import LOGGER

    class Slow:
        calls = []

        def predict(self, images, **_):
            self.calls.append(len(images))
            if len(images) > 1:
                LOGGER.warning("NMS time limit 2.400s exceeded")
                return [images[0], *("nothing" for _ in images[1:])]
            return [images[0]]

    assert pilot.look(Slow(), ["a", "b", "c"], "cpu") == ["a", "b", "c"]
    assert Slow.calls == [3, 1, 1, 1]


def test_gain_draws_whole_places():
    from sardrone.planted import final

    rows = [{"unit": u, "home": 10.0, "shift": -4.0} for u in "AABBBC"]
    assert final.gain(rows) == (6.0, 6.0, 6.0)
    mixed = rows + [{"unit": "D", "home": 0.0, "shift": 30.0}]
    middle, low, high = final.gain(mixed)
    assert low < 0 < high and low < middle < high


def test_detectors_are_not_tested_on_footage_they_saw():
    from sardrone.planted import flights, pilot

    assert ("v6", "SARD1") in flights.TRAINED_ON and ("v0", "SARD1") not in flights.TRAINED_ON
    assert "sard" in pilot.SEEN["v20"]


def test_split_and_both_hold_the_same_ingredients():
    from collections import Counter

    from sardrone.planted.pairing import RECIPE, paired

    who_where = {"control": ("source", "source"), "people": ("target", "source"), "ground": ("source", "target"), "both": ("target", "target")}
    used = {arm: [who_where[part] for part, _ in RECIPE[arm]] for arm in ("split", "both")}
    for i in (0, 1):
        assert Counter(u[i] for u in used["split"]) == Counter(u[i] for u in used["both"])
    assert paired([[1, 1], [1, 1]], [[0, 0], [0, 0]]) == (100.0, 100.0, 100.0)


def test_doses_change_only_who_stands_in_the_first_half():
    from sardrone.planted.doses import CHANGED, DOSES, PIECES, who

    for dose in DOSES:
        people = [who(n, dose) for n in range(PIECES)]
        assert len({k for role, k in people if role == "target"}) == dose
        assert people[CHANGED:] == [who(n, 0) for n in range(CHANGED, PIECES)]
        assert sum(role == "target" for role, _ in people) == (CHANGED if dose else 0)


def test_a_third_drone_gain_is_never_read_as_proof():
    from sardrone.planted.third import blocked, blocks_of, verdict

    assert verdict(80, -2, 4) == "the ground was enough here"
    assert "cannot tell" in verdict(80, 3, 9)
    assert verdict(80, -3, 8) == "undecided"
    assert verdict(96, -3, 3) == "no room to tell"
    block = blocks_of([{"kind": "real", "photo": f"{n // 2:03d}"} for n in range(80)] + [{"kind": "plain", "photo": "999"}])
    assert len(block) == 80 and np.bincount(block).tolist() == [8] * 10
    assert blocked(np.ones((3, 80)), np.zeros((3, 80)), block) == (100.0, 100.0, 100.0)


def test_the_fair_test_keeps_places_apart_and_resamples_whole_people():
    from sardrone.planted import fair

    assert not set(fair.TRAINING) & set(fair.TEST)
    assert fair.person_of("Actor007_a50_f0120.jpg") == 7
    who = np.repeat(np.arange(10), 6)
    one, zero = np.ones((3, 60)), np.zeros((3, 60))
    assert fair.prediction((one, zero), (zero, zero), who) == (100.0, 100.0, 100.0)
    assert fair.prediction((one, zero), (one, zero), who) == (0.0, 0.0, 0.0)


def test_few_photos_arms_differ_only_in_what_the_rules_say():
    from pathlib import Path

    from sardrone.planted.scarce import BUDGETS, HALF, PIECES, budget, recipe, verdict

    for n in range(PIECES):
        if n < HALF:
            assert recipe("real", n) == recipe("mixed", n) == ("real", "own")
        else:
            assert recipe("real", n)[1] == recipe("mixed", n)[1] == recipe("planted", n)[1] == "ground"
            assert recipe("real", n)[0] == "nobody"
    assert sum(recipe("mixed", n)[0] == "new" for n in range(PIECES)) == HALF // 2
    assert all(recipe("planted", n)[0] != "real" for n in range(PIECES))
    photos = {Path(f"Actor{person:03d}_{n}.jpg"): [(0, 0, 9, 9)] for person in range(30) for n in range(6)}
    chosen = budget(photos, np.random.default_rng(0))
    assert len({p.name[:8] for p in chosen}) == len(chosen) == max(BUDGETS)
    assert [verdict(0.8, *x) for x in ((1, 5), (-5, -1), (-1, 5))] == ["better", "worse", "undecided"]
    assert verdict(0.96, 1, 5) == "no room to tell"
