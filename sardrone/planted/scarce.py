"""With only a few labelled photos from a new drone: plant the people cut out of them, or just train on them?

    python -m sardrone.planted.scarce make         # first draw only, to look at
    python -m sardrone.planted.scarce train        # makes each draw, trains its arms, deletes the pieces
    python -m sardrone.planted.scarce report

RULES, written on 16 December 2026, before any piece was made or any detector trained for this test.

Why: planting needs people cut out of LABELLED photos of the new drone. Whoever has those photos can train on them
directly. If that works as well, planting is not worth the trouble. In `transplant.py`, with 100 labelled people, real
photos were ahead (93.1 against 87.9, and 88.4 against 85.3). Planting can only be useful where labels are few.

Known beforehand: the results of all earlier modules, also `fair.py` on these same test pieces.

1. The new drone: NOMAD, training and test part as in `fair.py` (51 and 47 people, no person and no kind of place in both).
   The old drones: HERIDAL and SARD TOGETHER, as anyone would use them, half of the shared pieces from each.
2. The budget: K labelled photos of K different people of the training part, one photo each, K = 5 or 20. The 5 are
   among the 20. Every arm gets exactly these photos: their people, and their ground. Nothing else from the new drone,
   not even its median size, which is taken from the K boxes.
3. Arms: 1,800 shared pieces of the old drones (1,200 with people, 600 empty), then 600 that differ:
       control   people cut out of the old drones, planted on the old drones' ground; nothing from the new drone
       real      1 to 300: pieces around the K real people, each time cut elsewhere; 301 to 600: empty ground of the K photos
       mixed     1 to 300: the same as `real`; 301 to 600: the same ground, but with people planted on it, half of them
                 the K people, half from the old drones
       planted   1 to 300: the K people planted on other ground of the K photos; 301 to 600: old drones' people planted
                 on the same ground as `real`. This is the recipe `both` of `fair.py`
   So `mixed` and `real` differ only in the people planted on 300 pieces, and `planted` never shows a real photo of
   a person from the new drone.
4. A person that GrabCut cannot cut out stays in the budget: `real` uses them, planting has to do without.
5. YOLO11n, 6 epochs, last weights, as before. Five draws, each with new people, photos, pieces and training seed,
   shared by its arms: 7 trainings a draw, 35 in all.
6. Test and measure: the pieces of `fair.py` (279 pictures of 47 people, 400 empty), people found at 0.25 wrong flags
   per empty piece. Intervals (95 %): draws resampled, and people resampled with all their pictures.
7. QUESTIONS, each answered by its interval alone, for K = 5 (the main case) and K = 20:
   A. Planting INSTEAD of the real photos: `planted` minus `real`. Above zero: planting is better. Below: worse.
   B. Planting ON TOP of the real photos: `mixed` minus `real`. Above zero: planting adds.
   Touching zero is "undecided", with the size of gain that is not ruled out.
   Where `real` finds 95 % or more there is "no room to tell".
8. WHAT FOLLOWS: if neither A nor B is above zero at K = 5, planting is dropped as a way to train detectors.
9. Limits: gains under about 5 points will probably stay undecided. `real` has 300 pieces with people, the others 600; a
   better recipe for few photos may exist. One small detector, actors, one new drone. The same test pieces were
   used in `fair.py`.

RESULT, 16 December 2026, 35 of 35 trainings: UNDECIDED FOUR TIMES, SO BY RULE 8 PLANTING IS DROPPED as a way to train
detectors. Share of the new drone's people found:

       photos   control   real   mixed   planted     A. planted minus real     B. mixed minus real
            5      73.5   79.2    79.9      79.9      +0.6 (-2.7 to +4.4)       +0.6 (-2.4 to +3.7)
           20      73.5   80.4    80.4      81.1      +0.7 (-3.8 to +6.0)       +0.0 (-2.9 to +3.4)

   This does not show that planting is equal or useless: a gain of up to about 4 points with 5 photos is not ruled out.
   Computed again with separate code: the same, to a few tenths at the ends of the intervals.
   Not planned, so only a hint: against `control`, 5 real photos +5.7 (-0.3 to +12.4), 20 real photos +6.9 (+1.1 to
   +12.3); 20 photos against 5, +1.2 (-3.1 to +5.6). No way of using the photos leads at every rate of wrong flags
   (0.05 to 1.0), and at 1.0 the gain over `control` is nearly gone.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np

from sardrone.planted import doses, fair, pilot, third, transplant
from sardrone.planted.plant import cut_out

OUT = pilot.HERE / "runs" / "planted" / "scarce"
BUDGETS, DRAWS, OLD = (5, 20), (1, 2, 3, 4, 5), ("heridal", "sard")
KINDS = ("real", "mixed", "planted")
ARMS = ("control", *(f"{kind}{k}" for k in BUDGETS for kind in KINDS))
PIECES, HALF = 600, 300


def recipe(kind: str, n: int) -> tuple[str, str]:
    """(who, where) of piece n. Who: real, new, old or nobody. Where: own (around the real person), ground, other, old."""
    if kind == "control":
        return "old", "old"
    if n < HALF:
        return ("new", "other") if kind == "planted" else ("real", "own")
    if kind == "real":
        return "nobody", "ground"
    return ("old" if kind == "planted" or n % 2 else "new"), "ground"


def budget(photos: dict, rng) -> list:
    """One photo each of the largest number of people, in a random order; the first K are the budget of K."""
    each: dict[int, list] = {}
    for path in photos:
        each.setdefault(fair.person_of(path.name), []).append(path)
    people = sorted(each)
    return [each[people[i]][rng.integers(len(each[people[i]]))] for i in rng.permutation(len(people))[: max(BUDGETS)]]


def make_shared(root, old: dict, rng) -> None:
    """As `doses.make_shared`, half from each old drone."""
    side = transplant.PIECE
    for i, name in enumerate(OLD):
        photos = old[name]
        everyone = [(path, box) for path, boxes in photos.items() for box in boxes]
        for n, j in enumerate(rng.permutation(len(everyone))[: transplant.REAL // 2]):
            path, box = everyone[j]
            piece, x, y = transplant.real_piece(photos, path, box, side, rng, edge=70)
            transplant.write(root / "shared", "train", f"base_{i}{n:04d}", piece, transplant.labels(photos[path], x, y, side))
        for n in range(transplant.EMPTY // 2):
            image, x, y, _ = transplant.empty_spot(photos, side, rng)
            transplant.write(root / "shared", "train", f"empty_{i}{n:04d}", image[y : y + side, x : x + side], [])


def make_budget(root, k: int, chosen: list, photos: dict, old_people: list, rng) -> dict:
    """The three arms that have the first k of the chosen photos."""
    side, own = transplant.PIECE, {path: photos[path] for path in chosen[:k]}
    clear, size = fair.keep_clear(own), transplant.median_size(own)
    people = [cut | {"scale": 1.0} for path, (box,) in own.items() if (cut := cut_out(pilot.read(path), box))]
    people = [p for p in people if max(p["mask"].shape) < side]
    if not people:
        raise ValueError("none of the budget's people could be cut out")
    olds = [p | {"scale": size / p["median"]} for p in old_people]
    olds = [p for p in olds if max(p["mask"].shape) * p["scale"] < side]

    def spot():
        return (rng.uniform(60, side - 60), rng.uniform(60, side - 60)), bool(rng.integers(2))

    def ground():
        image, x, y, _ = transplant.empty_spot(clear, side, rng)
        return image[y : y + side, x : x + side]

    for n in range(PIECES):
        if n < HALF:
            path = chosen[n % k]
            piece, x, y = transplant.real_piece(own, path, own[path][0], side, rng, edge=70)
            for kind in ("real", "mixed"):
                transplant.write(root / f"{kind}{k}", "train", f"extra_{n:04d}", piece, transplant.labels(own[path], x, y, side))
            doses.write_planted(root, f"planted{k}", n, ground(), people[n % len(people)], *spot())
            continue
        here, where = ground(), spot()
        transplant.write(root / f"real{k}", "train", f"extra_{n:04d}", here, [])
        for kind in ("mixed", "planted"):
            who = people if recipe(kind, n)[0] == "new" else olds
            doses.write_planted(root, f"{kind}{k}", n, here, who[n // 2 % len(who)] if kind == "mixed" else who[n % len(who)], *where)
    return {"cut_out": len(people), "median_size": size, "photos": [p.stem for p in own]}


def make_draw(draw: int) -> None:
    folder = OUT / f"draw{draw}"
    root = folder / "old-nomad"
    if (folder / "ready").exists():
        return
    shutil.rmtree(root, ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    rng, old, photos = np.random.default_rng([3603, draw]), transplant.development(), fair.part(fair.TRAINING)
    chosen = budget(photos, rng)
    old_people = [p | {"median": transplant.median_size(old[name])} for name in OLD for p in pilot.donors(old[name], transplant.DONORS // 2, rng)]
    old_people = [old_people[i] for i in rng.permutation(len(old_people))]
    make_shared(root, old, rng)
    record = {str(k): make_budget(root, k, chosen, photos, old_people, rng) for k in BUDGETS}
    side, fits = transplant.PIECE, [p | {"scale": 1.0} for p in old_people if max(p["mask"].shape) < transplant.PIECE]
    for n in range(PIECES):
        image, x, y, _ = transplant.empty_spot(old[OLD[n % 2]], side, rng)
        spot, flip = (rng.uniform(60, side - 60), rng.uniform(60, side - 60)), bool(rng.integers(2))
        doses.write_planted(root, "control", n, image[y : y + side, x : x + side], fits[n % len(fits)], spot, flip)
    for arm in ARMS:
        doses.write_yaml(root, arm)
    (folder / "budget.json").write_text(json.dumps(record, indent=1))
    for name, where in {"nomad": fair.OUT / "test_nomad", "old": OUT / "test_old"}.items():
        (folder / f"test_{name}").unlink(missing_ok=True)
        os.symlink(where, folder / f"test_{name}")
    (folder / "ready").touch()
    print("draw", draw, "made;", {k: (v["cut_out"], round(v["median_size"])) for k, v in record.items()}, "people cut out, median size", flush=True)


def make_test() -> None:
    """The new drone's test is that of `fair.py`; for the old drones every third piece of their tests, for information."""
    fair.make_test()
    doses.make_test()
    if (OUT / "test_old" / "items.json").exists():
        return
    (OUT / "test_old" / "pieces").mkdir(parents=True, exist_ok=True)
    rows = [r | {"file": f"../../../doses/test_{n}/pieces/{r['file']}", "drone": n} for n in OLD for r in json.loads((doses.OUT / f"test_{n}" / "items.json").read_text())[::3]]
    (OUT / "test_old" / "items.json").write_text(json.dumps(rows))


def score_file(arm: str, draw: int):
    return OUT / f"draw{draw}" / "scores" / f"old-nomad_{arm}_{500 + draw}.json"


def train(device: str) -> None:
    make_test()
    for draw in DRAWS:
        done = [score_file(arm, draw) for arm in ARMS]
        if all(d.exists() for d in done):
            continue
        make_draw(draw)
        for score in done:
            for _ in range(3):  # a new process each time: the GPU sometimes hangs
                if not score.exists():
                    subprocess.run([sys.executable, "-m", "sardrone.planted.scarce", "one", score.stem, str(draw), "--device", device], cwd=pilot.HERE)
        if all(d.exists() for d in done):
            shutil.rmtree(OUT / f"draw{draw}" / "old-nomad", ignore_errors=True)
            (OUT / f"draw{draw}" / "ready").unlink(missing_ok=True)


def verdict(real: float, low: float, high: float) -> str:
    if real >= fair.NO_ROOM:
        return "no room to tell"
    return "better" if low > 0 else "worse" if high < 0 else "undecided"


def report() -> None:
    rows = json.loads((fair.OUT / "test_nomad" / "items.json").read_text())
    who = np.unique([fair.person_of(r["photo"]) for r in rows if r["kind"] == "real"], return_inverse=True)[1]
    ready = [d for d in DRAWS if all(score_file(arm, d).exists() for arm in ARMS)]
    print(f"{len(ready)} of {len(DRAWS)} draws, {len(who)} pictures of {who.max() + 1} people")
    if not ready:
        return
    h = {arm: [transplant.found(json.loads(score_file(arm, d).read_text())["target"], rows) for d in ready] for arm in ARMS}
    for arm in ARMS:
        print(f"  {arm:10s} {100 * np.mean(h[arm]):5.1f}   draws {[round(100 * float(x.mean()), 1) for x in h[arm]]}")
    for k in BUDGETS:
        for letter, kind in (("A", "planted"), ("B", "mixed")):
            middle, low, high = third.blocked(h[f"{kind}{k}"], h[f"real{k}"], who)
            print(f"  {letter}. {k:2d} photos, {kind} minus real: {middle:+.1f} ({low:+.1f} to {high:+.1f})  {verdict(np.mean(h[f'real{k}']), low, high)}", flush=True)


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
