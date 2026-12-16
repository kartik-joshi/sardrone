"""A third drone, first look: is its ground enough, or does it need its people too?

    python -m sardrone.planted.third train        # makes each draw, trains its arms, deletes the pieces
    python -m sardrone.planted.third report

RULES, written on 15 December 2026, before anything here was made or trained.

Why: with two drones, new people on top of the new ground helped in one direction (+9.8) and not clearly in the
other (+1.0) (`doses.py`). The one WiSARD colour flight on disk (264 photos) is a third drone.

WHAT THIS FLIGHT CANNOT SHOW. It films the same FOUR people at one rocky hilltop from start to end (seen on the
photos before these rules were written). A detector trained on its people is tested on those same four people. So a
gain from its people may only be recognising them, and must NOT be reported as "this drone needs new people".
The other way round it is a hard test: if even those same four people add little, the ground was enough here.

1. Target: the flight. Photos 1 to 112 give ground and people, photos 153 to 264 are the test, 40 between unused.
   Two sources: HERIDAL and SARD. YOLO11n, 6 epochs, 1,200 + 600 shared source pieces, and 600 that differ:
       control  source people on SOURCE ground
       ground   the same source people, spots and flips, on TARGET ground
       both     as `ground`, but in pieces 0 to 299 stand 100 cut-outs of the target's people
   `ground` and `both` are d0 and d100 of `doses.py`. All cut-outs are scaled to the target's median size.
2. Three draws, each with new donors, pieces and training seed, shared by its arms: 18 trainings.
3. Photos with fewer than four labelled people give no empty pieces: somebody in them may be unlabelled.
4. Test: every labelled person in the test photos and 400 empty pieces. Measure as before: people found at 0.25
   wrong flags per empty piece.
5. Intervals (95 %): draws resampled, and the test photos in 10 blocks of consecutive photos, because
   neighbouring photos are nearly the same picture. They say nothing about other people or places.
6. FIRST QUESTION, does the new ground help? Yes if `ground` minus `control` is above zero with its whole interval
   from BOTH sources. One: "mixed".
7. SECOND QUESTION, was the ground enough? `both` minus `ground`, for each source:
       whole interval below +5 points                  "the ground was enough here"
       whole interval above zero                       "its people add, or the detector knows the four: cannot tell"
       anything else                                   "undecided"
   If `ground` already finds 95 % or more, there is no room to gain, and the answer is "no room to tell".
8. Whatever comes out, it is one flight, one place and four people: a hint about what to test on a larger set.

CHANGED while the first pieces were made, before any training: a SARD close-up, scaled to this drone, did not fit in
a piece. People too large for a piece are passed over and the next one drawn is used.

RESULT, 15 December 2026, all 18 trainings. First question: MIXED, with opposite signs.
                       control  ground   both   ground minus control      both minus ground
    HERIDAL -> WiSARD     84.7    93.6   92.1   +8.9 (+1.4 to +17.7)      -1.6 (-6.1 to +2.1)
    SARD -> WiSARD        67.5    59.2   79.6   -8.3 (-14.3 to -2.7)     +20.4 (+6.7 to +31.5)
Second question. From HERIDAL: the ground was enough here. From SARD: its people add, or the detector knows the four:
cannot tell. From SARD the new ground alone made the detector WORSE; why was not tested.
Recomputed with separate code: same, and the signs are the same at 0.1, 0.5 and 1.0 wrong flags, though some intervals
of `ground` minus `control` then touch zero. Seen, not predicted: the same flight gives opposite answers for two
sources, so what is missing depends on what the detector was trained on, not only on the new drone.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np

from sardrone.planted import doses, final, pilot, transplant

OUT = pilot.HERE / "runs" / "planted" / "third"
ARMS, SOURCES, DRAWS = ("control", "ground", "both"), ("heridal", "sard"), (1, 2, 3)
TARGET, LAST_TRAINING, FIRST_TEST, PEOPLE, BLOCKS = "wisard", 112, 152, 4, 10


def halves() -> tuple[dict, dict]:
    flight = list(final.units()["WISARD"].items())
    return dict(flight[:LAST_TRAINING]), dict(flight[FIRST_TEST:])


def complete(photos: dict) -> dict:
    """Photos in which all four people are labelled, so an empty piece is truly empty."""
    return {path: boxes for path, boxes in photos.items() if len(boxes) >= PEOPLE}


def make_test() -> None:
    folder = OUT / f"test_{TARGET}"
    if (folder / "items.json").exists():
        return
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "pieces").mkdir(parents=True)
    photos, rng, rows = halves()[1], np.random.default_rng(3404), []

    def keep(name, image, x, y, row):
        pilot.cv2.imwrite(str(folder / "pieces" / name), image[y : y + pilot.SIDE, x : x + pilot.SIDE], [pilot.cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append(row | {"file": name})

    for n, (path, box) in enumerate((p, b) for p, boxes in photos.items() for b in boxes):
        image = pilot.read(path)
        x, y = pilot.piece_around(image.shape, ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), rng)
        keep(f"real_{n:04d}.jpg", image, x, y, {"kind": "real", "box": [box[0] - x, box[1] - y, box[2] - x, box[3] - y], "photo": path.stem})
    for n in range(transplant.TEST_EMPTY):
        image, x, y, path = transplant.empty_spot(complete(photos), pilot.SIDE, rng)
        keep(f"plain_{n:04d}.jpg", image, x, y, {"kind": "plain", "box": [0, 0, 1, 1], "photo": path.stem})
    (folder / "items.json").write_text(json.dumps(rows))


def make_direction(root, source: str, photos: dict, rng, target: str = TARGET, empty: dict | None = None) -> None:
    """`empty`: the target's photos and what to keep clear of when its ground is cut; default: the complete photos."""
    side, people = transplant.PIECE, doses.cut_people(source, target, photos, rng, spare=10)
    doses.make_shared(root, photos[source], rng)
    grounds = {"control": photos[source], "target": complete(photos[target]) if empty is None else empty}
    for n in range(doses.PIECES):
        ground = {}
        for where, pool in grounds.items():
            image, x, y, _ = transplant.empty_spot(pool, side, rng)
            ground[where] = image[y : y + side, x : x + side]
        spot, flip = (rng.uniform(60, side - 60), rng.uniform(60, side - 60)), bool(rng.integers(2))
        for arm in ARMS:
            role, k = doses.who(n, transplant.DONORS if arm == "both" else 0)
            doses.write_planted(root, arm, n, ground["control" if arm == "control" else "target"], people[role][k], spot, flip)
    for arm in ARMS:
        doses.write_yaml(root, arm)


def make_draw(draw: int) -> None:
    folder = OUT / f"draw{draw}"
    if (folder / "ready").exists():
        return
    for source in SOURCES:
        shutil.rmtree(folder / f"{source}-{TARGET}", ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    photos = transplant.development() | {TARGET: halves()[0]}
    for i, source in enumerate(SOURCES):
        make_direction(folder / f"{source}-{TARGET}", source, photos, np.random.default_rng([3403, draw, i]))
        print("draw", draw, source, "->", TARGET, "made", flush=True)
    tests = {TARGET: OUT, "heridal": doses.OUT, "sard": doses.OUT}
    for name, where in tests.items():
        (folder / f"test_{name}").unlink(missing_ok=True)
        os.symlink(where / f"test_{name}", folder / f"test_{name}")
    (folder / "ready").touch()


def names(draw: int) -> list[str]:
    return [f"{source}-{TARGET}_{arm}_{300 + draw}" for source in SOURCES for arm in ARMS]


def train(device: str) -> None:
    make_test()
    doses.make_test()
    for draw in DRAWS:
        folder = OUT / f"draw{draw}"
        done = {name: folder / "scores" / f"{name}.json" for name in names(draw)}
        if all(d.exists() for d in done.values()):
            continue
        make_draw(draw)
        for name, score in done.items():
            for _ in range(3):  # a new process each time: the GPU sometimes hangs
                if not score.exists():
                    subprocess.run([sys.executable, "-m", "sardrone.planted.third", "one", name, str(draw), "--device", device], cwd=pilot.HERE)
        if all(d.exists() for d in done.values()):
            for source in SOURCES:
                shutil.rmtree(folder / f"{source}-{TARGET}", ignore_errors=True)
            (folder / "ready").unlink(missing_ok=True)


def blocks_of(rows) -> np.ndarray:
    """For every person in the test, the number of their block of consecutive photos."""
    photos = sorted({r["photo"] for r in rows if r["kind"] == "real"})
    block = {photo: i * BLOCKS // len(photos) for i, photo in enumerate(photos)}
    return np.array([block[r["photo"]] for r in rows if r["kind"] == "real"])


def blocked(a, b, block, draws: int = 4000) -> tuple[float, float, float]:
    """Mean of a minus b in points with its 95 % interval: draws, and whole blocks of photos, resampled."""
    d, rng, count, out = np.array(a) - np.array(b), np.random.default_rng(0), block.max() + 1, []
    total, size = np.array([np.bincount(block, row, count) for row in d]), np.bincount(block)
    for _ in range(draws):
        pick = rng.integers(0, count, count)
        out.append(total[rng.integers(0, len(d), len(d))][:, pick].sum() / (len(d) * size[pick].sum()))
    return 100 * float(d.mean()), *(100 * float(v) for v in np.percentile(out, (2.5, 97.5)))


def verdict(ground: float, low: float, high: float) -> str:
    if ground >= 95:
        return "no room to tell"
    if high < 5:
        return "the ground was enough here"
    return "its people add, or the detector knows the four: cannot tell" if low > 0 else "undecided"


def report() -> None:
    rows = json.loads((OUT / f"test_{TARGET}" / "items.json").read_text())
    block = blocks_of(rows)
    for source in SOURCES:
        hits: dict[str, list] = {arm: [] for arm in ARMS}
        for draw in DRAWS:
            files = {arm: OUT / f"draw{draw}" / "scores" / f"{source}-{TARGET}_{arm}_{300 + draw}.json" for arm in ARMS}
            if all(f.exists() for f in files.values()):
                for arm, f in files.items():
                    hits[arm].append(transplant.found(json.loads(f.read_text())["target"], rows))
        print(f"\n{source} -> {TARGET}, {len(hits['both'])} of {len(DRAWS)} draws, {len(block)} people")
        if not hits["both"]:
            continue
        for arm in ARMS:
            print(f"  {arm:8s} {100 * np.mean(hits[arm]):5.1f}   draws {[round(100 * float(h.mean()), 1) for h in hits[arm]]}")
        print("  ground minus control: %+.1f (%+.1f to %+.1f)" % blocked(hits["ground"], hits["control"], block))
        gain = blocked(hits["both"], hits["ground"], block)
        print("  both minus ground: %+.1f (%+.1f to %+.1f)" % gain, "|", verdict(100 * float(np.mean(hits["ground"])), *gain[1:]), flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("make", "train", "one", "report"))
    parser.add_argument("name", nargs="?")
    parser.add_argument("draw", nargs="?", type=int)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args(argv)
    if args.command == "make":
        make_test()
        make_draw(DRAWS[0])
    elif args.command == "train":
        train(args.device)
    elif args.command == "one":
        transplant.OUT = OUT / f"draw{args.draw}"
        transplant.train_one(args.name, args.device)
    else:
        report()


if __name__ == "__main__":
    main()
