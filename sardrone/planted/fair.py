"""A third drone, fair test: NEW people in NEW places. Does the detector's old training decide what it is missing?

    python -m sardrone.planted.fair train        # makes each draw, trains its arms, deletes the pieces
    python -m sardrone.planted.fair report

RULES, written on 15 December 2026, before any piece was made or any detector trained for this test.

Why: on the one WiSARD flight (`third.py`) new ground helped the detector trained on HERIDAL and hurt the one trained
on SARD, and new people helped only the second. But that flight shows the same four people throughout, so the gain could
be recognising them. NOMAD (Russell Bernal and others, WACV 2024, CC BY 4.0) has 100 people in several kinds of place.

Known beforehand: the numbers of `doses.py` and `third.py`, NOMAD's labels, and a look at its pictures.

1. Target: 583 NOMAD pictures of 98 people, filmed at the 50 m setting, one labelled person each, at least 80 % visible,
   up to 6 per person. Whole kinds of place are kept apart, so no person and no kind of place is in both parts:
       training  Paintball, Lake, Farm, Golf Course     test  School, Forest, Quarry, Field
   Sources: HERIDAL and SARD, as before.
2. Arms as in `third.py`, 600 pieces that differ after 1,800 shared source pieces; YOLO11n, 6 epochs:
       control  source people on SOURCE ground
       ground   the same source people, spots and flips, on TARGET ground
       both     as `ground`, but in pieces 0 to 299 stand 100 cut-outs of the target's people
3. Three draws, each with new donors, pieces and training seed, shared by its arms: 18 trainings.
4. Other people in the pictures (NOMAD labels only its actor) were looked for with detector v21, score 0.15 or more. Its
   6,231 finds were grouped by likeness and one of each of the 2,659 groups was looked at by eye. Two spots may hold
   people: two umbrellas (person 35, test part) and two still figures in a pit (person 50, training part), 6 pictures
   each. Empty pieces keep clear of them (`BYSTANDERS`). The detector found 471 of the 583 labelled people, so it can
   miss others: the 400 empty test pieces are also looked at one by one before any training. A person found there is
   added to the list and the test pieces are made again.
   Done on 15 December 2026, before any training: no person seen in the 400 pieces (looked at in a quarter of their
   size, 18 of them larger). The first version of this rule wrongly put all 12 pictures in the training part; only the
   text was wrong, the list and the pieces are the same.
5. Test: every labelled person of the test part, and 400 empty pieces from it. Measure as before: people found at 0.25
   wrong flags per empty piece.
6. Intervals (95 %): draws resampled, and PEOPLE resampled with all their pictures.
7. QUESTIONS, each answered by its interval alone:
   A. Does the new ground help? `ground` minus `control` above zero from BOTH sources. One only: "mixed".
   B. Do new people add to it? `both` minus `ground` above zero, said for each source. Here a gain cannot be
      recognising the test people.
   C. THE PREDICTION from `third.py`: new people add more for the detector trained on SARD than for the one trained on
      HERIDAL. Supported if (`both` minus `ground` from SARD) minus (the same from HERIDAL) is above zero.
   Where `ground` finds 95 % or more there is no room to gain, and B and C are "no room to tell".
8. Limits: two sources differ in many ways, so C would show THAT the source matters and not WHY. Actors, one small
   detector, cut-outs, ground pieces chosen with the labels.

RESULT, 16 December 2026, all 18 trainings, 279 pictures of 47 new people in new places.
                      control  ground   both   A. ground minus control    B. both minus ground
    HERIDAL -> NOMAD     61.5    71.7   81.0   +10.2 (+2.9 to +17.4)      +9.3 (+4.5 to +14.3)
    SARD -> NOMAD        73.6    73.7   79.2    +0.1 (-7.4 to +8.4)       +5.5 (-2.9 to +14.0)
A. MIXED: the new ground clearly helped from HERIDAL only.
B. New people add from HERIDAL; from SARD undecided.
C. The prediction is NOT supported: -3.8 (-13.5 to +5.4), and the mean points the other way.
Recomputed with separate code: same. No crash, no training repeated. The 24 empty pieces that drew wrong flags most
often were looked at again: no person seen.
Afterwards, NOT one of the questions above: new ground and new people together (`both` minus `control`) gave +19.5
(+12.3 to +27.1) from HERIDAL and +5.6 (+2.8 to +8.5) from SARD, and was higher at 0.05, 0.1, 0.5 and 1.0 wrong flags
too. `both` was also the higher of the two in the four earlier cases (`transplant.py`, `third.py`).

NOTE added on 18 December 2026: the looks "by eye" in rule 4 and in the result (the 2,659 groups, the 400 empty test
pieces, the 24 pieces looked at again) were made by an AI assistant from the pictures, not by a person. No person has
repeated them yet.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np

from sardrone.planted import doses, pilot, third, transplant

OUT = pilot.HERE / "runs" / "planted" / "fair"
NOMAD = pilot.HERE / "data" / "real" / "nomad"
PICTURES = pilot.Path(__file__).with_name("nomad_pictures.json")  # the 583 pictures used: file, person, NOMAD's download id
ARMS, SOURCES, DRAWS, TARGET = third.ARMS, third.SOURCES, third.DRAWS, "nomad"
TRAINING, TEST = ("Paintball", "Lake", "Farm", "Golf Course"), ("School", "Forest", "Quarry", "Field")
NO_ROOM = 0.95
BYSTANDERS = pilot.HERE / "sardrone" / "planted" / "nomad_bystanders.json"


def person_of(name: str) -> int:
    return int(name[len("Actor") :][:3])


def kinds() -> dict[int, str]:
    """The kind of place each person was filmed in; nothing else is read about them."""
    rows = json.loads((NOMAD / "labels" / "metadata.json").read_text())
    return {r["id"]: r["environmental"]["location"].split(" (")[0] for r in rows}


def part(places) -> dict:
    """{picture: [box]} for the chosen pictures of these kinds of place."""
    chosen, kind = {p["file"] for p in json.loads(PICTURES.read_text())}, kinds()
    out = {}
    for row in json.loads((NOMAD / "labels" / "annotations.json").read_text()):
        name = row["file_name"]
        if name in chosen and kind[person_of(name)] in places:
            x, y, w, h = row["annotations"][0]["bbox"]
            out[NOMAD / "images" / name] = [(x, y, x + w, y + h)]
    return out


def keep_clear(photos: dict) -> dict:
    """The same pictures with the unlabelled people added, for cutting empty ground."""
    others = json.loads(BYSTANDERS.read_text())
    return {path: boxes + [tuple(b) for b in others.get(path.name, [])] for path, boxes in photos.items()}


def make_test() -> None:
    folder = OUT / f"test_{TARGET}"
    if (folder / "items.json").exists():
        return
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "pieces").mkdir(parents=True)
    photos, rng, rows = part(TEST), np.random.default_rng(3504), []

    def keep(name, image, x, y, row):
        pilot.cv2.imwrite(str(folder / "pieces" / name), image[y : y + pilot.SIDE, x : x + pilot.SIDE], [pilot.cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append(row | {"file": name})

    for n, (path, (box,)) in enumerate(photos.items()):
        image = pilot.read(path)
        x, y = pilot.piece_around(image.shape, ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), rng)
        keep(f"real_{n:04d}.jpg", image, x, y, {"kind": "real", "box": [box[0] - x, box[1] - y, box[2] - x, box[3] - y], "photo": path.stem})
    clear = keep_clear(photos)
    for n in range(transplant.TEST_EMPTY):
        image, x, y, path = transplant.empty_spot(clear, pilot.SIDE, rng)
        keep(f"plain_{n:04d}.jpg", image, x, y, {"kind": "plain", "box": [0, 0, 1, 1], "photo": path.stem})
    (folder / "items.json").write_text(json.dumps(rows))


def make_draw(draw: int) -> None:
    folder = OUT / f"draw{draw}"
    if (folder / "ready").exists():
        return
    for source in SOURCES:
        shutil.rmtree(folder / f"{source}-{TARGET}", ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    photos = transplant.development() | {TARGET: part(TRAINING)}
    for i, source in enumerate(SOURCES):
        rng = np.random.default_rng([3503, draw, i])
        third.make_direction(folder / f"{source}-{TARGET}", source, photos, rng, TARGET, keep_clear(photos[TARGET]))
        print("draw", draw, source, "->", TARGET, "made", flush=True)
    for name, where in {TARGET: OUT, "heridal": doses.OUT, "sard": doses.OUT}.items():
        (folder / f"test_{name}").unlink(missing_ok=True)
        os.symlink(where / f"test_{name}", folder / f"test_{name}")
    (folder / "ready").touch()


def score_file(source: str, arm: str, draw: int):
    return OUT / f"draw{draw}" / "scores" / f"{source}-{TARGET}_{arm}_{400 + draw}.json"


def train(device: str) -> None:
    make_test()
    doses.make_test()
    for draw in DRAWS:
        done = [score_file(source, arm, draw) for source in SOURCES for arm in ARMS]
        if all(d.exists() for d in done):
            continue
        make_draw(draw)
        for score in done:
            for _ in range(3):  # a new process each time: the GPU sometimes hangs
                if not score.exists():
                    subprocess.run([sys.executable, "-m", "sardrone.planted.fair", "one", score.stem, str(draw), "--device", device], cwd=pilot.HERE)
        if all(d.exists() for d in done):
            for source in SOURCES:
                shutil.rmtree(OUT / f"draw{draw}" / f"{source}-{TARGET}", ignore_errors=True)
            (OUT / f"draw{draw}" / "ready").unlink(missing_ok=True)


def prediction(sard: tuple, heridal: tuple, who, draws: int = 4000) -> tuple[float, float, float]:
    """(both - ground from SARD) - (both - ground from HERIDAL), in points. The same people are in both, so they are
    resampled together; each source has its own draws."""
    a, b = (np.array(x[0]) - np.array(x[1]) for x in (sard, heridal))
    rng, count, size, out = np.random.default_rng(0), who.max() + 1, np.bincount(who), []
    sums = [np.array([np.bincount(who, row, count) for row in d]) for d in (a, b)]
    for _ in range(draws):
        pick = rng.integers(0, count, count)
        means = [s[rng.integers(0, len(s), len(s))][:, pick].sum() / (len(s) * size[pick].sum()) for s in sums]
        out.append(means[0] - means[1])
    return 100 * float(a.mean() - b.mean()), *(100 * float(v) for v in np.percentile(out, (2.5, 97.5)))


def report() -> None:
    rows = json.loads((OUT / f"test_{TARGET}" / "items.json").read_text())
    who = np.unique([person_of(r["photo"]) for r in rows if r["kind"] == "real"], return_inverse=True)[1]
    hits: dict = {}
    for source in SOURCES:
        ready = [d for d in DRAWS if all(score_file(source, arm, d).exists() for arm in ARMS)]
        print(f"\n{source} -> {TARGET}, {len(ready)} of {len(DRAWS)} draws, {len(who)} pictures of {who.max() + 1} people")
        if not ready:
            return
        h = {arm: [transplant.found(json.loads(score_file(source, arm, d).read_text())["target"], rows) for d in ready] for arm in ARMS}
        for arm in ARMS:
            print(f"  {arm:8s} {100 * np.mean(h[arm]):5.1f}   draws {[round(100 * float(x.mean()), 1) for x in h[arm]]}")
        print("  A. ground minus control: %+.1f (%+.1f to %+.1f)" % third.blocked(h["ground"], h["control"], who))
        print("  B. both minus ground: %+.1f (%+.1f to %+.1f)" % third.blocked(h["both"], h["ground"], who))
        if np.mean(h["ground"]) >= NO_ROOM:
            print("  `ground` finds 95 % or more: B and C are \"no room to tell\"")
        hits[source] = (h["both"], h["ground"])
    print("\nC. people add more from SARD than from HERIDAL: %+.1f (%+.1f to %+.1f)" % prediction(hits["sard"], hits["heridal"], who), flush=True)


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
