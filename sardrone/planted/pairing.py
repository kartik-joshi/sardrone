"""Does it matter that the new people stand on the new ground? A second training test.

    python -m sardrone.planted.pairing train        # makes each draw, trains its arms, deletes the pieces
    python -m sardrone.planted.pairing report

RULES, written on 14 December 2026 at 02:45, before anything here was made or trained.

Why: after two of the three rounds of `transplant.py`, neither the target's people alone nor its ground
alone closed much of the gap, but both together did: more than the two gains added up. That was SEEN in
the results, not predicted, so it needs a test of its own with a fair opponent. `both` there had 600 pieces
with target people and target ground; `people` and `ground` each lacked one ingredient completely.

1. Same set-up as `transplant.py` (two directions, YOLO11n, 6 epochs, 1,200 + 600 shared source pieces and
   600 that differ, 100 donors per drone). Arms:
       control  source people planted on source ground
       split    300 pieces target people on SOURCE ground + 300 pieces source people on TARGET ground
       both     300 pieces target people on TARGET ground + 300 pieces source people on SOURCE ground
   `split` and `both` hold the same numbers of target people, source people, target ground and source
   ground. Only who stands where is different.
2. Five draws. Each has new donors, new pieces and a new training seed (no draw of `transplant.py` again).
3. Test: 500 SARD people from the second half, drawn anew, and the HERIDAL test photos (all 337 people, the
   same as before, there are no others), in newly placed pieces, with 400 new empty pieces each.
4. MAIN NUMBER: `both` minus `split`, share of target people found at 0.25 wrong flags per empty piece.
5. CLAIM: "pairing matters", if the 95 % interval (people and draws resampled, arms paired by draw) is above
   zero in BOTH directions. One direction: "mixed". Neither: what counts is having both ingredients.
6. If fewer than five draws finish, the report says how many, and the rules stay the same.

RESULT, 14 December 2026, all five draws: the claim is NOT supported in either direction.
                      control  split  both   both minus split
    HERIDAL -> SARD      71.4   81.8  81.3   -0.6 (-5.2 to +3.5)
    SARD -> HERIDAL      77.2   84.7  87.1   +2.4 (-3.0 to +9.1)
A small effect of pairing is not ruled out. Not the question asked, but shown by the same runs: `split` minus
`control` is +10.4 (+4.2 to +19.4) and +7.5 (+3.3 to +11.6).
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

OUT = pilot.HERE / "runs" / "planted" / "pairing"
ARMS, DRAWS = ("control", "split", "both"), (1, 2, 3, 4, 5)
# arm -> (folder of `transplant.make_training`, which half of its 600 pieces)
RECIPE = {"control": (("control", 0), ("control", 1)), "split": (("people", 0), ("ground", 1)), "both": (("both", 0), ("control", 1))}


def use(draw: int):
    """Lets the functions of `transplant.py` work in this draw's own folder."""
    transplant.OUT = OUT / f"draw{draw}"
    return transplant.OUT


def make_test() -> None:
    if (OUT / "test_sard" / "items.json").exists() and (OUT / "test_heridal" / "items.json").exists():
        return
    transplant.OUT = OUT
    for name, held in transplant.held_out().items():
        shutil.rmtree(OUT / f"test_{name}", ignore_errors=True)
        transplant.make_test(name, held, seed=2304)


def make_draw(draw: int) -> None:
    folder = use(draw)
    if (folder / "ready").exists():
        return
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    photos = transplant.development()
    for source, target in transplant.DIRECTIONS:
        transplant.make_training(source, target, photos, seed=2303 + 10 * draw)
        root = folder / f"{source}-{target}"
        for arm, halves in RECIPE.items():
            mix(root, arm, halves)
        for old in ("source", "real", "control", "people", "ground", "both"):
            shutil.rmtree(root / old)
    for name in ("heridal", "sard"):
        os.symlink(OUT / f"test_{name}", folder / f"test_{name}")
    (folder / "ready").touch()


def mix(root, arm: str, halves) -> None:
    for part, half in halves:
        for n in range(300 * half, 300 * half + 300):
            for kind, ending in (("images", "jpg"), ("labels", "txt")):
                to = root / f"mix_{arm}" / kind / "train"
                to.mkdir(parents=True, exist_ok=True)
                shutil.copy(root / part / kind / "train" / f"extra_{n:04d}.{ending}", to / f"extra_{n:04d}.{ending}")
    (root / f"{arm}.yaml").write_text(f"path: {root}\ntrain:\n  - shared/images/train\n  - mix_{arm}/images/train\nval: mix_{arm}/images/train\nnames:\n  0: person\n")


def train(device: str) -> None:
    make_test()
    for draw in DRAWS:
        names = [f"{s}-{t}_{arm}_{100 + draw}" for s, t in transplant.DIRECTIONS for arm in ARMS]
        done = [OUT / f"draw{draw}" / "scores" / f"{n}.json" for n in names]
        if all(d.exists() for d in done):
            continue
        make_draw(draw)
        for name, score in zip(names, done):
            for _ in range(3):
                if not score.exists():
                    subprocess.run([sys.executable, "-m", "sardrone.planted.pairing", "one", name, str(draw), "--device", device], cwd=pilot.HERE)
        if all(d.exists() for d in done):  # keep the scores and the weights, not 2 GB of pieces
            for s, t in transplant.DIRECTIONS:
                shutil.rmtree(OUT / f"draw{draw}" / f"{s}-{t}", ignore_errors=True)
            (OUT / f"draw{draw}" / "ready").unlink(missing_ok=True)


def paired(a, b, draws: int = 4000) -> tuple[float, float, float]:
    d, rng, out = np.array(a) - np.array(b), np.random.default_rng(0), []
    for _ in range(draws):
        out.append(d[rng.integers(0, len(d), len(d))][:, rng.integers(0, d.shape[1], d.shape[1])].mean())
    return 100 * float(d.mean()), *(100 * float(v) for v in np.percentile(out, (2.5, 97.5)))


def report() -> None:
    for source, target in transplant.DIRECTIONS:
        rows = json.loads((OUT / f"test_{target}" / "items.json").read_text())
        hits: dict[str, list] = {a: [] for a in ARMS}
        for draw in DRAWS:
            files = {a: OUT / f"draw{draw}" / "scores" / f"{source}-{target}_{a}_{100 + draw}.json" for a in ARMS}
            if all(f.exists() for f in files.values()):
                for a, f in files.items():
                    hits[a].append(transplant.found(json.loads(f.read_text())["target"], rows))
        print(f"\n{source} -> {target}, {len(hits['both'])} of {len(DRAWS)} draws")
        if not hits["both"]:
            continue
        for a in ARMS:
            print(f"  {a:8s} {100 * np.mean(hits[a]):5.1f}   draws {[round(100 * float(h.mean()), 1) for h in hits[a]]}")
        for a, b in (("both", "split"), ("both", "control"), ("split", "control")):
            print(f"  {a} minus {b}: " + "%+.1f (%+.1f to %+.1f)" % paired(hits[a], hits[b]), flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("train", "one", "report"))
    parser.add_argument("name", nargs="?")
    parser.add_argument("draw", nargs="?", type=int)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args(argv)
    if args.command == "train":
        train(args.device)
    elif args.command == "one":
        use(args.draw)
        transplant.train_one(args.name, args.device)
    else:
        report()


if __name__ == "__main__":
    main()
