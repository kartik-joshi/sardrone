"""Is it the people or the ground? A training test of why a detector fails on a new drone.

    python -m sardrone.planted.transplant make            # training sets and test pieces
    python -m sardrone.planted.transplant train           # every arm, direction and seed
    python -m sardrone.planted.transplant report

RULES, written on 13 December 2026, before any detector of this test was trained.

Why: in the pilot (`pilot.py`, development photos) detectors trained on one drone's photos (HERIDAL)
kept finding that drone's people when they were planted in the other drone's photos (SARD), and missed
the other drone's people even on familiar ground. Those people were in the training photos, so it
could be memory. And it only describes detectors; it does not show what would repair them.

1. Two directions: HERIDAL -> SARD and SARD -> HERIDAL (source -> target). Detector: YOLO11n as
   published, trained 6 epochs (first: 10) on 512 px pieces shown at 640, last weights, three seeds per arm.
2. Every arm has the same 1,200 source pieces with real people and 600 source pieces of empty ground,
   plus 600 pieces that differ:
       source   more real source pieces with people                 (nothing from the target)
       control  source people planted on source ground              (what planting itself does)
       people   TARGET people planted on source ground
       ground   source people planted on TARGET ground
       both     target people planted on target ground
       real     real target pieces with people, from the same photos as the target people
   Planted people are 100 cut-outs per drone, scaled so their median size is the target's, in all
   planted arms: size is no difference between the arms.
3. Test on photos not opened for this study before: the second half of SARD (500 people drawn) and
   the 101 HERIDAL test photos (all people), in pieces of 1,024 px shown at 1,280, and 400 pieces
   without people from the same photos.
4. MAIN NUMBER: share of the target's real people found when the detector may raise 0.25 wrong flags
   per empty piece (about 3 per photo of 12 Mpx). Same measure for every arm.
5. CLAIM to test, in each direction: `people` finds more than `ground`, mean of three seeds, with the
   95 % interval of the difference (resampling people, and seeds within arms) above zero.
   It is called supported only if it holds in BOTH directions. One direction: "mixed".
6. Also reported whatever it is: every arm minus `control`, and the share of the gap from `source` to
   `real` that `people` and `ground` each close.
7. Known limits: two drones, one small detector, `people` carries the camera's look of the person
   (sharpness, colour, compression) as well as pose and clothes. The HERIDAL test photos were used once
   before, for v21; nothing was chosen on them for this study. The same volunteers may appear in both
   halves of SARD, so part of a gain there can be those individuals, not "people seen by this drone".

CHANGED the same evening, before any arm had finished or been tested: 6 epochs instead of 10, because
36 runs would have taken 10 hours. A run that the Mac's GPU crashes is started again from the
beginning with the same seed, at most three times.

RESULT, 14 December 2026, all 36 runs: the claim is NOT supported; the difference points the other way.
`people` minus `ground`: HERIDAL -> SARD -5.3 points (-10.2 to +0.2), SARD -> HERIDAL -12.4 (-18.2 to -6.9).
                      source  control  people  ground  both  real
    HERIDAL -> SARD     76.2     76.1    73.1    78.4  87.9  93.1
    SARD -> HERIDAL     77.1     76.2    73.0    85.4  85.3  88.4
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np

from sardrone.photoreview import evaluate
from sardrone.planted import pilot
from sardrone.planted.plant import plant

OUT = pilot.HERE / "runs" / "planted" / "transplant"
ARMS = ("source", "control", "people", "ground", "both", "real")
DIRECTIONS = (("heridal", "sard"), ("sard", "heridal"))
SEEDS = (1, 2, 3)
PIECE, EPOCHS = 512, 6
REAL, EMPTY, EXTRA, DONORS = 1200, 600, 600, 100
TEST_PEOPLE, TEST_EMPTY = 500, 400
WRONG_PER_PIECE = 0.25


def development() -> dict[str, dict]:
    return {"heridal": pilot.heridal_development(), "sard": pilot.sard_half(True)}


def held_out() -> dict[str, dict]:
    evaluate.HERIDAL = pilot.HERIDAL
    return {"heridal": pilot.heridal_people(evaluate.photos("test")), "sard": pilot.sard_half(False)}


def labels(people, x: int, y: int, side: int) -> list[tuple]:
    from sardrone.photoreview.real import labels_in

    return labels_in((x, y, x + side, y + side), people)


def empty_spot(photos: dict, side: int, rng):
    """A piece without any part of a labelled person: (image, x, y, photo)."""
    paths = list(photos)
    while True:
        path = paths[rng.integers(len(paths))]
        image = pilot.read(path)
        x, y = (int(rng.integers(0, length - side + 1)) for length in (image.shape[1], image.shape[0]))
        if not any(b[0] < x + side and b[2] > x and b[1] < y + side and b[3] > y for b in photos[path]):
            return image, x, y, path


def real_piece(photos, path, box, side: int, rng, edge: int):
    image = pilot.read(path)
    x, y = pilot.piece_around(image.shape, ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), rng, side, edge)
    return image[y : y + side, x : x + side], x, y


def median_size(photos) -> float:
    return float(np.median([pilot.size_of(b) for boxes in photos.values() for b in boxes]))


def write(folder, part: str, name: str, piece, lines) -> None:
    for kind in ("images", "labels"):
        (folder / kind / part).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / "images" / part / f"{name}.jpg"), piece, [cv2.IMWRITE_JPEG_QUALITY, 95])
    (folder / "labels" / part / f"{name}.txt").write_text("".join(f"0 {a:.6f} {b:.6f} {c:.6f} {d:.6f}\n" for a, b, c, d in lines))


def make_training(source: str, target: str, photos: dict[str, dict], seed: int = 1303) -> None:
    root = OUT / f"{source}-{target}"
    rng = np.random.default_rng(seed + (source == "sard"))
    target_size = median_size(photos[target])
    people = {name: [p | {"scale": target_size / median_size(photos[name])} for p in pilot.donors(photos[name], DONORS, rng)] for name in photos}

    def drawn(name, count):
        everyone = [(path, box) for path, boxes in photos[name].items() for box in boxes]
        order = np.concatenate([rng.permutation(len(everyone)) for _ in range(count // len(everyone) + 1)])[:count]
        return [everyone[i] for i in order]

    def real(folder, name, count, tag):
        for n, (path, box) in enumerate(drawn(name, count)):
            piece, x, y = real_piece(photos[name], path, box, PIECE, rng, edge=70)
            write(folder, "train", f"{tag}_{n:04d}", piece, labels(photos[name][path], x, y, PIECE))

    real(root / "shared", source, REAL, "base")
    for n in range(EMPTY):
        image, x, y, _ = empty_spot(photos[source], PIECE, rng)
        write(root / "shared", "train", f"empty_{n:04d}", image[y : y + PIECE, x : x + PIECE], [])
    real(root / "source", source, EXTRA, "extra")
    donor_photos = {p["from"] for p in people[target]}
    only = {path: boxes for path, boxes in photos[target].items() if path.stem in donor_photos}
    photos_of_donors = photos | {target: only}
    kept, photos = photos, photos_of_donors
    real(root / "real", target, EXTRA, "extra")
    photos = kept
    for arm, (who, where) in {"control": (source, source), "people": (target, source), "ground": (source, target), "both": (target, target)}.items():
        for n in range(EXTRA):
            image, x, y, _ = empty_spot(photos[where], PIECE, rng)
            person = people[who][n % len(people[who])]
            spot = (rng.uniform(60, PIECE - 60), rng.uniform(60, PIECE - 60))
            piece, (x0, y0, x1, y1) = plant(image[y : y + PIECE, x : x + PIECE], person, spot, person["scale"], bool(rng.integers(2)))
            write(root / arm, "train", f"extra_{n:04d}", piece, [((x0 + x1) / 2 / PIECE, (y0 + y1) / 2 / PIECE, (x1 - x0) / PIECE, (y1 - y0) / PIECE)])
    for arm in ARMS:
        (root / f"{arm}.yaml").write_text(f"path: {root}\ntrain:\n  - shared/images/train\n  - {arm}/images/train\nval: {arm}/images/train\nnames:\n  0: person\n")
    print(source, "->", target, {k: len(v) for k, v in people.items()}, "people cut out,", len(only), "target photos", flush=True)


def make_test(name: str, photos: dict, seed: int = 1304) -> None:
    rng, folder, rows = np.random.default_rng(seed + (name == "sard")), OUT / f"test_{name}", []
    (folder / "pieces").mkdir(parents=True)
    for n, (path, box) in enumerate(pilot.draw_people(photos, TEST_PEOPLE, rng)):
        piece, x, y = real_piece(photos, path, box, pilot.SIDE, rng, edge=130)
        cv2.imwrite(str(folder / "pieces" / f"real_{n:04d}.jpg"), piece, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"kind": "real", "file": f"real_{n:04d}.jpg", "box": [box[0] - x, box[1] - y, box[2] - x, box[3] - y], "photo": path.stem})
    for n in range(TEST_EMPTY):
        image, x, y, path = empty_spot(photos, pilot.SIDE, rng)
        cv2.imwrite(str(folder / "pieces" / f"plain_{n:04d}.jpg"), image[y : y + pilot.SIDE, x : x + pilot.SIDE], [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"kind": "plain", "file": f"plain_{n:04d}.jpg", "box": [0, 0, 1, 1], "photo": path.stem})
    (folder / "items.json").write_text(json.dumps(rows))
    print("test", name, len(photos), "photos", sum(r["kind"] == "real" for r in rows), "people", flush=True)


def look_at_test(model, name: str, device: str, batch: int = 8) -> list:
    from sardrone.train import tiled

    folder, out = OUT / f"test_{name}", []
    rows = json.loads((folder / "items.json").read_text())
    for start in range(0, len(rows), batch):
        part = rows[start : start + batch]
        for row, result in zip(part, pilot.look(model, [pilot.read(folder / "pieces" / r["file"]) for r in part], device)):
            plain = row["kind"] == "plain"
            out.append([round(float(s), 5) for s in tiled._person_boxes(result)[1]] if plain else round(pilot.best_marks(result, row["box"]), 5))
    return out


def train_one(name: str, device: str) -> None:
    from ultralytics import YOLO

    direction, arm, seed = name.split("_")
    source, target = direction.split("-")
    start, run = time.monotonic(), OUT / "train" / name
    shutil.rmtree(run, ignore_errors=True)
    YOLO(str(pilot.home() / ".cache/ultralytics/yolo11n.pt")).train(
        data=str(OUT / direction / f"{arm}.yaml"), project=str(run.parent), name=run.name, epochs=EPOCHS, cache="ram",
        imgsz=640, batch=16, device=device, workers=4, seed=int(seed), optimizer="AdamW", lr0=0.001, lrf=0.01,
        warmup_epochs=1.0, warmup_bias_lr=0.0, close_mosaic=2, flipud=0.5, val=False, plots=False, verbose=False)  # fmt: skip
    model = YOLO(str(run / "weights" / "last.pt"))
    scores = {"target": look_at_test(model, target, device), "source": look_at_test(model, source, device)}
    (OUT / "scores").mkdir(parents=True, exist_ok=True)
    (OUT / "scores" / f"{name}.json").write_text(json.dumps(scores))
    with open(OUT / "done.log", "a") as log:
        log.write(f"{name} {(time.monotonic() - start) / 60:.1f} min\n")


def train(device: str) -> None:
    """Whole rounds (one seed of everything) first, so a night cut short still leaves a complete comparison."""
    for name in [f"{s}-{t}_{arm}_{seed}" for seed in SEEDS for s, t in DIRECTIONS for arm in ARMS]:
        for attempt in range(3):  # a new process each time: the GPU sometimes hangs, and takes the process with it
            if (OUT / "scores" / f"{name}.json").exists():
                break
            if attempt:
                with open(OUT / "done.log", "a") as log:
                    log.write(f"{name} failed, again\n")
            subprocess.run([sys.executable, "-m", "sardrone.planted.transplant", "one", name, "--device", device], cwd=pilot.HERE)


def cutoff(plain_scores, wrong_per_piece: float = WRONG_PER_PIECE) -> float:
    """The lowest score at which empty pieces raise at most this many flags each."""
    scores = np.sort([s for piece in plain_scores for s in piece])[::-1]
    allowed = int(wrong_per_piece * len(plain_scores))
    return 0.0 if len(scores) <= allowed else float(np.nextafter(scores[allowed], 1))


def found(scores, rows) -> np.ndarray:
    cut = cutoff([s for s, r in zip(scores, rows) if r["kind"] == "plain"])
    return np.array([max(s, 1e-9) >= cut and s > 0 for s, r in zip(scores, rows) if r["kind"] == "real"], float)


def difference(a: list[np.ndarray], b: list[np.ndarray], draws: int = 4000) -> tuple[float, float, float]:
    """Mean of a minus mean of b in points, 95 % interval: people resampled in pairs, seeds within each arm."""
    a, b, rng = np.array(a), np.array(b), np.random.default_rng(0)
    out = []
    for _ in range(draws):
        who = rng.integers(0, a.shape[1], a.shape[1])
        out.append(a[rng.integers(0, len(a), len(a))][:, who].mean() - b[rng.integers(0, len(b), len(b))][:, who].mean())
    return 100 * float(a.mean() - b.mean()), *(100 * float(v) for v in np.percentile(out, (2.5, 97.5)))


def report() -> dict:
    summary = {}
    for source, target in DIRECTIONS:
        hits = {}
        for where, name in (("target", target), ("source", source)):
            rows = json.loads((OUT / f"test_{name}" / "items.json").read_text())
            for arm in ARMS:
                files = sorted((OUT / "scores").glob(f"{source}-{target}_{arm}_*.json"))
                if files:
                    hits[where, arm] = [found(json.loads(f.read_text())[where], rows) for f in files]
        print(f"\n{source} -> {target}: share of people found (%), at {WRONG_PER_PIECE} wrong flags per empty piece")
        for arm in ARMS:
            if ("target", arm) in hits:
                each = [round(100 * h.mean(), 1) for h in hits["target", arm]]
                at_home = np.mean([h.mean() for h in hits["source", arm]])
                print(f"  {arm:8s} {np.mean(each):5.1f}   seeds {each}   on the source drone {100 * at_home:.1f}")
        if ("target", "people") in hits and ("target", "ground") in hits:
            summary[f"{source}-{target}"] = difference(hits["target", "people"], hits["target", "ground"])
            print("  people minus ground: %+.1f points (%+.1f to %+.1f)" % summary[f"{source}-{target}"])
            for arm in ARMS:
                if arm != "control" and ("target", arm) in hits and ("target", "control") in hits:
                    print(f"  {arm} minus control: %+.1f (%+.1f to %+.1f)" % difference(hits["target", arm], hits["target", "control"]))
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("make", "train", "one", "report"))
    parser.add_argument("name", nargs="?", help="for `one`: heridal-sard_people_1")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args(argv)
    if args.command == "make":
        photos = development()
        for source, target in DIRECTIONS:
            make_training(source, target, photos)
        for name, held in held_out().items():
            make_test(name, held)
    elif args.command == "train":
        train(args.device)
    elif args.command == "one":
        train_one(args.name, args.device)
    else:
        report()


if __name__ == "__main__":
    main()
