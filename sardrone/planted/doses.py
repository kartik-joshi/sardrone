"""Once the new ground is in the training, how many of the new drone's people are needed?

    python -m sardrone.planted.doses train        # makes each draw, trains its arms, deletes the pieces
    python -m sardrone.planted.doses report

RULES, written on 15 December 2026, before anything here was made or trained.

Why: `transplant.py` and `pairing.py` found that the target's ground helps, and ground and people together
help in both directions. A team can photograph the new ground for nothing; filming people costs work.

1. Set-up of `transplant.py` (two directions, YOLO11n, 6 epochs, 1,200 + 600 shared source pieces and 600 that
   differ). Arms d0, d5, d20, d100: the number of different target people (cut-outs) used.
2. In every arm the 600 pieces are the SAME 600 pieces of TARGET ground, with a person at the same spot and with
   the same flip. In pieces 300 to 599 stand source people, the same in every arm. In pieces 0 to 299 stand the
   first 5, 20 or 100 target people of the draw, repeated to fill the 300; in d0 source people.
   So the number of pasted people never changes, only how many different target people there are.
3. Three draws, each with new donors, new pieces and a new training seed, shared by its four arms.
4. Test: 500 SARD people of the second half, drawn anew, and all 337 of the HERIDAL test photos, newly placed, with
   400 new empty pieces each. Measure as before: target people found at 0.25 wrong flags per empty piece.
5. FIRST QUESTION, do new people add anything once the ground is there? Yes, if d100 minus d0 has its 95 %
   interval (people and draws resampled, arms paired by draw) above zero in BOTH directions. One: "mixed".
6. SECOND QUESTION, asked in a direction only where the first is yes: the smallest dose that keeps at least half of
   the gain of d100, as a description, with its interval. Three draws cannot prove that two doses are equal,
   and the report must not say so.
7. Known limits: cut-outs, not individuals: several may show the same volunteer, also in the test half of SARD.
   Ground pieces were chosen with the labels, as pieces without people. Two drones, one small detector.

RESULT, 15 December 2026, all 24 trainings: MIXED. New people add in one direction only.
                       d0     d5    d20   d100   d100 minus d0
    HERIDAL -> SARD   75.6   81.3   83.5   85.4   +9.8 (+5.7 to +14.0)
    SARD -> HERIDAL   84.6   86.1   84.3   85.6   +1.0 (-2.5 to +5.0)
Second question, HERIDAL -> SARD only: the smallest dose that keeps half of the gain is 5 people, +5.7, but its
interval (-2.2 to +13.4) includes zero. 20 people: +7.9 (+2.1 to +14.7). This does not show that 5 or 20 are as
good as 100. SARD -> HERIDAL: a gain of up to about 5 points is not ruled out.
Recomputed with separate code: same; the first answer is the same at 0.1, 0.5 and 1.0 wrong flags.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np

from sardrone.planted import pilot, transplant
from sardrone.planted.pairing import paired
from sardrone.planted.plant import plant

OUT = pilot.HERE / "runs" / "planted" / "doses"
DOSES, DRAWS = (0, 5, 20, 100), (1, 2, 3)
PIECES, CHANGED = 600, 300


def who(n: int, dose: int) -> tuple[str, int]:
    """Who stands in piece n: ("target" or "source", number of the donor)."""
    return ("target", n % dose) if n < CHANGED and dose else ("source", n % transplant.DONORS)


def make_test() -> None:
    if all((OUT / f"test_{name}" / "items.json").exists() for name in ("sard", "heridal")):
        return
    transplant.OUT = OUT
    for name, held in transplant.held_out().items():
        shutil.rmtree(OUT / f"test_{name}", ignore_errors=True)
        transplant.make_test(name, held, seed=3304)


def cut_people(source: str, target: str, photos, rng, spare: int = 0) -> dict[str, list[dict]]:
    """The draw's people of both drones, scaled so that their median size is the target's. People too large for a
    piece after that are passed over; `spare` is how many extra to cut for it."""
    size, people = transplant.median_size(photos[target]), {}
    for role, name in (("source", source), ("target", target)):
        scale = size / transplant.median_size(photos[name])
        cut = [p | {"scale": scale} for p in pilot.donors(photos[name], transplant.DONORS + spare, rng)]
        people[role] = [p for p in cut if max(p["mask"].shape) * scale < transplant.PIECE][: transplant.DONORS]
        if len(people[role]) < transplant.DONORS:
            raise ValueError(f"only {len(people[role])} people cut out of {name}")
    return people


def make_shared(root, photos: dict, rng) -> None:
    """The source pieces that every arm has: real people, and empty ground."""
    side = transplant.PIECE
    everyone = [(path, box) for path, boxes in photos.items() for box in boxes]
    order = np.concatenate([rng.permutation(len(everyone)) for _ in range(transplant.REAL // len(everyone) + 1)])[: transplant.REAL]
    for n, i in enumerate(order):
        path, box = everyone[i]
        piece, x, y = transplant.real_piece(photos, path, box, side, rng, edge=70)
        transplant.write(root / "shared", "train", f"base_{n:04d}", piece, transplant.labels(photos[path], x, y, side))
    for n in range(transplant.EMPTY):
        image, x, y, _ = transplant.empty_spot(photos, side, rng)
        transplant.write(root / "shared", "train", f"empty_{n:04d}", image[y : y + side, x : x + side], [])


def write_planted(root, arm: str, n: int, ground, person: dict, spot, flip: bool) -> None:
    side = transplant.PIECE
    piece, (x0, y0, x1, y1) = plant(ground.copy(), person, spot, person["scale"], flip)
    line = ((x0 + x1) / 2 / side, (y0 + y1) / 2 / side, (x1 - x0) / side, (y1 - y0) / side)
    transplant.write(root / arm, "train", f"extra_{n:04d}", piece, [line])


def write_yaml(root, arm: str) -> None:
    (root / f"{arm}.yaml").write_text(f"path: {root}\ntrain:\n  - shared/images/train\n  - {arm}/images/train\nval: {arm}/images/train\nnames:\n  0: person\n")


def make_direction(root, source: str, target: str, photos, rng) -> None:
    side, people = transplant.PIECE, cut_people(source, target, photos, rng)
    make_shared(root, photos[source], rng)
    for n in range(PIECES):
        image, x, y, _ = transplant.empty_spot(photos[target], side, rng)
        ground, spot, flip = image[y : y + side, x : x + side], (rng.uniform(60, side - 60), rng.uniform(60, side - 60)), bool(rng.integers(2))
        for dose in DOSES:
            role, k = who(n, dose)
            write_planted(root, f"d{dose}", n, ground, people[role][k], spot, flip)
    for dose in DOSES:
        write_yaml(root, f"d{dose}")


def make_draw(draw: int) -> None:
    folder = OUT / f"draw{draw}"
    if (folder / "ready").exists():
        return
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    photos = transplant.development()
    for i, (source, target) in enumerate(transplant.DIRECTIONS):
        make_direction(folder / f"{source}-{target}", source, target, photos, np.random.default_rng([3303, draw, i]))
        print("draw", draw, source, "->", target, "made", flush=True)
    for name in ("heridal", "sard"):
        os.symlink(OUT / f"test_{name}", folder / f"test_{name}")
    (folder / "ready").touch()


def train(device: str) -> None:
    make_test()
    for draw in DRAWS:
        folder = OUT / f"draw{draw}"
        names = [f"{s}-{t}_d{dose}_{200 + draw}" for s, t in transplant.DIRECTIONS for dose in DOSES]
        done = [folder / "scores" / f"{n}.json" for n in names]
        if all(d.exists() for d in done):
            continue
        make_draw(draw)
        for name, score in zip(names, done):
            for _ in range(3):  # a new process each time: the GPU sometimes hangs
                if not score.exists():
                    subprocess.run([sys.executable, "-m", "sardrone.planted.doses", "one", name, str(draw), "--device", device], cwd=pilot.HERE)
        if all(d.exists() for d in done):
            for s, t in transplant.DIRECTIONS:
                shutil.rmtree(folder / f"{s}-{t}", ignore_errors=True)
            (folder / "ready").unlink(missing_ok=True)


def report() -> None:
    for source, target in transplant.DIRECTIONS:
        rows = json.loads((OUT / f"test_{target}" / "items.json").read_text())
        hits: dict[int, list] = {d: [] for d in DOSES}
        for draw in DRAWS:
            files = {d: OUT / f"draw{draw}" / "scores" / f"{source}-{target}_d{d}_{200 + draw}.json" for d in DOSES}
            if all(f.exists() for f in files.values()):
                for d, f in files.items():
                    hits[d].append(transplant.found(json.loads(f.read_text())["target"], rows))
        print(f"\n{source} -> {target}, {len(hits[0])} of {len(DRAWS)} draws")
        if not hits[0]:
            continue
        for d in DOSES:
            print(f"  {d:3d} people {100 * np.mean(hits[d]):5.1f}   draws {[round(100 * float(h.mean()), 1) for h in hits[d]]}")
        for a, b in ((100, 0), (20, 0), (5, 0), (100, 20), (100, 5)):
            print(f"  {a} minus {b}: " + "%+.1f (%+.1f to %+.1f)" % paired(hits[a], hits[b]), flush=True)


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
