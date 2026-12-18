"""Pilot: does planting people predict how many real people a detector finds?

    python -m sardrone.planted.pilot make
    python -m sardrone.planted.pilot run [DETECTOR ...]
    python -m sardrone.planted.pilot report

Uses development photos only: HERIDAL photos that are not near a test photo (`photoreview/real.py`)
and the first half of the SARD frames. The HERIDAL test photos, the second half of SARD and WiSARD are
not opened here; they are for one final test with rules fixed after this pilot.

Every person, real or planted, is judged the same way: one 1,024 px piece of the photo, the person at
a random place in it, shown to the detector at 1,280 px. The best score among the boxes that mark the
person (`photoreview/evaluate.py`) is kept, so the share found is known at every cut-off.

kinds   real      labelled people where they are                           (the truth)
        cross     people from the OTHER drone, planted in these photos     (the estimate)
        same      people from the same drone, planted in other photos      (control: paste marks)
        ground    empty ground cut and planted the same way                (control: paste marks)
`cross` people are scaled by one number so their median size equals this set's. A team knows that
number from flying height and camera.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np

from sardrone.photoreview import evaluate

HERE = Path(__file__).resolve().parents[2]
SIDE, SHOWN = 1024, 1280
SEED = 1301
DETECTORS = ("v0", "v1", "v4", "v6", "v8", "v9", "v13", "v19", "v20", "v21", "yolo26s", "yolo26m")
CUTOFFS = (0.05, 0.1, 0.2)
SEEN = {"v4": {"sard"}, "v6": {"sard"}, "v8": {"sard"}, "v13": {"sard"}, "v19": {"heridal"}, "v20": {"heridal", "sard"}, "v21": {"heridal"}}
# SEEN: sets with photos in the detector's training (docs/DEVLOG.md). Their rows are shown, not counted in the errors.
LOWEST = 0.02  # boxes below this score are not kept


def home() -> Path:
    """The main checkout, which holds the photos and the weights (git keeps neither)."""
    if os.environ.get("SARDRONE_HOME"):
        return Path(os.environ["SARDRONE_HOME"])
    common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=HERE, capture_output=True, text=True)
    return Path(common.stdout.strip()).parent if common.returncode == 0 else HERE


HERIDAL = home() / "data" / "real" / "heridal" / "heridal_keras_retinanet_voc"
SARD = home() / "data" / "real" / "sard" / "SARD"
OUT = HERE / "runs" / "planted" / "pilot"


def heridal_people(stems) -> dict[Path, list[tuple]]:
    evaluate.HERIDAL = HERIDAL
    return {HERIDAL / "JPEGImages" / f"{s}.jpg": evaluate.truth(s) for s in stems}


def heridal_development() -> dict[Path, list[tuple]]:
    split = json.loads((home() / "runs" / "exports" / "heridal-real" / "split.json").read_text())
    return heridal_people(sorted(split["val"] + split["train"]))


def sard_all() -> dict[Path, list[tuple]]:
    people: dict[str, list[tuple]] = {}
    with open(SARD / "sard_person_labels.csv", newline="") as f:
        for row in csv.DictReader(f):
            people.setdefault(Path(row["filename"]).stem, []).append(tuple(float(row[k]) for k in ("xmin", "ymin", "xmax", "ymax")))
    files = sorted(SARD.glob("gss*.jpg"), key=lambda p: int(p.stem[3:]))
    return {p: people.get(p.stem, []) for p in files}


def sard_half(first: bool, gap: int = 50) -> dict[Path, list[tuple]]:
    photos = list(sard_all().items())
    middle = len(photos) // 2
    return dict(photos[: middle - gap] if first else photos[middle + gap :])


def read(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"cannot read {path}")
    return image


def piece_around(shape, centre, rng, side: int = SIDE, edge: int = 130) -> tuple[int, int]:
    """Top left of a piece with `centre` at a random place at least `edge` px inside it, where the photo allows."""
    out = []
    for c, length in ((centre[0], shape[1]), (centre[1], shape[0])):
        low, high = max(c - side + edge, 0), min(c - edge, length - side)
        out.append(int(rng.uniform(low, high)) if high > low else int(np.clip(c - side / 2, 0, max(length - side, 0))))
    return out[0], out[1]


def size_of(box) -> float:
    return max(box[2] - box[0], box[3] - box[1])


def draw_people(photos: dict, count: int, rng) -> list[tuple]:
    everyone = [(path, box) for path, boxes in photos.items() for box in boxes]
    return [everyone[i] for i in rng.permutation(len(everyone))[:count]]


def donors(photos: dict, count: int, rng) -> list[dict]:
    from sardrone.planted.plant import cut_out

    out = []
    for path, box in draw_people(photos, 3 * count, rng):
        others = [b for b in photos[path] if b != box]
        if any(b[0] < box[2] and b[2] > box[0] and b[1] < box[3] and b[3] > box[1] for b in others):
            continue  # two people in one box
        piece = cut_out(read(path), box)
        if piece:
            out.append(piece | {"from": path.stem, "size": size_of(box)})
        if len(out) == count:
            break
    return out


def ground_donors(photos: dict, like: list[dict], rng) -> list[dict]:
    """Empty ground cut with the outlines of real people, so only the paste marks are left."""
    out, paths = [], list(photos)
    for person in like:
        h, w = person["mask"].shape
        for _ in range(50):
            path = paths[rng.integers(len(paths))]
            image = read(path)
            x, y = int(rng.uniform(0, image.shape[1] - w)), int(rng.uniform(0, image.shape[0] - h))
            if not any(b[0] < x + w and b[2] > x and b[1] < y + h and b[3] > y for b in photos[path]):
                out.append(person | {"crop": image[y : y + h, x : x + w].copy(), "from": path.stem})
                break
    return out


def make(count: int) -> None:
    from sardrone.planted.plant import plant

    rng = np.random.default_rng(SEED)
    sets = {"heridal": heridal_development(), "sard": sard_half(True)}
    library = {name: donors(photos, count, rng) for name, photos in sets.items()}
    medians = {name: float(np.median([size_of(b) for boxes in photos.values() for b in boxes])) for name, photos in sets.items()}
    (OUT / "pieces").mkdir(parents=True, exist_ok=True)
    rows = []

    def keep(name, kind, n, piece, box, origin, donor):
        file = f"{name}_{kind}_{n:04d}.jpg"
        cv2.imwrite(str(OUT / "pieces" / file), piece, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"set": name, "kind": kind, "file": file, "box": [round(float(v), 1) for v in box], "photo": origin, "donor": donor})

    for name, photos in sets.items():
        other = next(n for n in sets if n != name)
        for n, (path, box) in enumerate(draw_people(photos, count, rng)):
            image = read(path)
            x, y = piece_around(image.shape, ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), rng)
            keep(name, "real", n, image[y : y + SIDE, x : x + SIDE], (box[0] - x, box[1] - y, box[2] - x, box[3] - y), path.stem, "")
        paths = list(photos)
        kinds = {"cross": (library[other], medians[name] / medians[other]), "same": (library[name], 1.0),
                 "ground": (ground_donors(photos, library[name], rng), 1.0)}  # fmt: skip
        for kind, (people, scale) in kinds.items():
            for n, person in enumerate(people):
                path = paths[rng.integers(len(paths))]
                image = read(path)
                spot = (rng.uniform(0, image.shape[1]), rng.uniform(0, image.shape[0]))
                x, y = piece_around(image.shape, spot, rng)
                piece = image[y : y + SIDE, x : x + SIDE]
                planted, box = plant(piece, person, (spot[0] - x, spot[1] - y), scale, flip=bool(rng.integers(2)))
                keep(name, kind, n, planted, box, path.stem, person["from"])
                if kind == "cross":
                    keep(name, "before", n, piece, box, path.stem, "")  # was something flagged there already?
        print(name, len(photos), "photos, median size", medians[name], {k: sum(r["set"] == name and r["kind"] == k for r in rows) for k in ("real", "cross", "same", "ground")}, flush=True)
    (OUT / "items.json").write_text(json.dumps(rows))


def load(detector: str):
    os.environ.setdefault("YOLO_OFFLINE", "true")
    from ultralytics import YOLO

    weights = {"v0": home() / ".cache/ultralytics/yolo11n.pt", "v21": home() / "runs/train/v21/weights/best.pt"}.get(detector)
    if weights is None:
        weights = home() / "runs/pretrained" / f"{detector}.pt" if detector.startswith("yolo") else home() / "runs/train" / detector / "weights/best.pt"
    return YOLO(str(weights))


def look(model, images, device: str) -> list:
    """The detector on a few pieces. If a batch takes the library too long (a large model is enough), it
    warns and returns NO boxes for the rest of the batch, which would count as people missed. Such a
    batch is done again one by one: the library only gives up after a picture, so one alone is complete."""
    import logging

    from ultralytics.utils import LOGGER

    class Stop(logging.Handler):
        late = False

        def emit(self, record):
            self.late |= "time limit" in record.getMessage()

    watch = Stop()
    LOGGER.addHandler(watch)
    try:
        results = model.predict(images, imgsz=SHOWN, device=device, conf=LOWEST, max_det=300, verbose=False)
    finally:
        LOGGER.removeHandler(watch)
    if watch.late and len(images) > 1:
        return [result for image in images for result in look(model, [image], device)]
    return results


def best_marks(result, box) -> float:
    """The highest score among the person boxes that mark `box`; 0 if there is none."""
    from sardrone.train import tiled

    boxes, scores = tiled._person_boxes(result)
    return max((float(s) for b, s in zip(boxes, scores) if evaluate.marks(b, box)), default=0.0)


def run(detectors, device: str, folder: Path = OUT, batch: int = 8) -> None:
    rows = json.loads((folder / "items.json").read_text())
    for name in detectors:
        path = folder / f"scores_{name}.json"
        if path.exists():
            continue
        model, out = load(name), []
        for start in range(0, len(rows), batch):
            part = rows[start : start + batch]
            images = [read(folder / "pieces" / r["file"]) for r in part]
            for row, result in zip(part, look(model, images, device)):
                out.append(round(best_marks(result, row["box"]), 5))
        path.write_text(json.dumps(out))
        print(name, "done", flush=True)


def shares(folder: Path = OUT) -> dict:
    rows = json.loads((folder / "items.json").read_text())
    out = {}
    for path in sorted(folder.glob("scores_*.json")):
        scores = np.array(json.loads(path.read_text()))
        for name in sorted({r["set"] for r in rows}):
            for kind in sorted({r["kind"] for r in rows}):
                pick = np.array([r["set"] == name and r["kind"] == kind for r in rows])
                out[path.stem.removeprefix("scores_"), name, kind] = scores[pick]
    return out


def report() -> None:
    table = shares()
    detectors = sorted({k[0] for k in table}, key=lambda d: DETECTORS.index(d))
    for cut in CUTOFFS:
        print(f"\ncut-off {cut}: share found (%)")
        errors = {"cross": [], "same": [], "home": []}
        for name, other in (("heridal", "sard"), ("sard", "heridal")):
            print(f"  {name:8s} real cross same ground before | real on the other set")
            for d in detectors:
                s = {k: 100 * (table[d, name, k] >= cut).mean() for k in ("real", "cross", "same", "ground", "before")}
                home_share = 100 * (table[d, other, "real"] >= cut).mean()
                print(f"  {d:8s} " + " ".join(f"{s[k]:5.0f}" for k in s) + f" | {home_share:5.0f}")
                if SEEN.get(d):  # it would compare places it knows with places it does not
                    continue
                for k, v in (("cross", s["cross"]), ("same", s["same"]), ("home", home_share)):
                    errors[k].append(v - s["real"])
        for k, v in errors.items():
            print(f"  {k}: mean absolute error {np.abs(v).mean():.1f} points, mean error {np.mean(v):+.1f} ({len(v)} cases, detectors that saw neither set)")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("make", "run", "report"))
    parser.add_argument("detectors", nargs="*")
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args(argv)
    if args.command == "make":
        make(args.count)
    elif args.command == "run":
        run(args.detectors or DETECTORS, args.device)
    else:
        report()


if __name__ == "__main__":
    main()
