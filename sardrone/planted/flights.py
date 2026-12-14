"""Development study: every place is a "new flight". Can its share of people found be told without labels?

    python -m sardrone.planted.flights make
    python -m sardrone.planted.flights run [DETECTOR ...]
    python -m sardrone.planted.flights report

Photos: the development photos of `pilot.py` only. Units: the five HERIDAL places and SARD_BLOCKS
stretches of SARD video. The same people are planted in every unit, so for a "new" unit u we can use
people who do not come from u, planted both in u and in the other units, whose labels we have.

Estimates of the share of people found in u (none uses u's labels, except its median person size in
pixels, which stands for knowing the flying height and the camera):
    home      the share found in the other units
    scores    a line from the mean score of the boxes to the share found, fitted on the other units
    planted   the share of planted people found in u
    shift     home + (planted in u) - (the same people planted in the other units), on the logit scale
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from sardrone.planted import pilot
from sardrone.planted.plant import plant, with_halo

OUT = pilot.HERE / "runs" / "planted" / "flights"
SARD_BLOCKS = 5
DONORS_PER_UNIT, REAL_PER_UNIT, PLAIN_PER_UNIT = 20, 250, 100
SEED = 1302
TRAINED_ON = {("v19", "JAS"), ("v19", "MED"), ("v19", "VRD")}
TRAINED_ON |= {(d, u) for d in ("v20", "v21") for u in ("JAS", "MED", "VRD")}
# 300 photos from SARD frames 1 to 621 were in the training of these (docs/DEVLOG.md); v20 started from v6
TRAINED_ON |= {(d, f"SARD{k}") for d in ("v4", "v6", "v8", "v13", "v20") for k in (1, 2, 3, 4)}


def units() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for path, boxes in pilot.heridal_development().items():
        out.setdefault(path.stem.split("_")[1], {})[path] = boxes
    sard = list(pilot.sard_half(True).items())
    edges = np.linspace(0, len(sard), SARD_BLOCKS + 1).astype(int)
    for k in range(SARD_BLOCKS):
        out[f"SARD{k + 1}"] = dict(sard[edges[k] + 10 * (k > 0) : edges[k + 1] - 10 * (k < SARD_BLOCKS - 1)])
    return out


def make(all_units: dict[str, dict], out, seed: int = SEED, donor_units: dict | None = None, kinds=("tight", "halo")) -> None:
    """`donor_units`: where the planted people come from; the units themselves if not given."""
    rng = np.random.default_rng(seed)
    (out / "pieces").mkdir(parents=True, exist_ok=True)
    rows = []

    def median(photos):
        return float(np.median([pilot.size_of(b) for boxes in photos.values() for b in boxes]))

    library = []
    for name, photos in (donor_units or all_units).items():
        people = pilot.donors(photos, DONORS_PER_UNIT, rng)
        library += [p | {"unit": name, "unit_median": median(photos)} for p in people]

    def keep(unit, kind, n, piece, box, photo, donor=None, donor_unit=""):
        file = f"{unit}_{kind}_{n:04d}.jpg"
        cv2.imwrite(str(out / "pieces" / file), piece, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"unit": unit, "kind": kind, "file": file, "box": [round(float(v), 1) for v in box], "photo": photo,
                     "donor": donor, "donor_unit": donor_unit})  # fmt: skip

    for unit, photos in all_units.items():
        paths, middle = list(photos), median(photos)
        for n, (path, box) in enumerate(pilot.draw_people(photos, REAL_PER_UNIT, rng)):
            image = pilot.read(path)
            x, y = pilot.piece_around(image.shape, ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), rng)
            keep(unit, "real", n, image[y : y + pilot.SIDE, x : x + pilot.SIDE], (box[0] - x, box[1] - y, box[2] - x, box[3] - y), path.stem)
        for n in range(len(library) + PLAIN_PER_UNIT):
            path = paths[rng.integers(len(paths))]
            image = pilot.read(path)
            spot = (rng.uniform(0, image.shape[1]), rng.uniform(0, image.shape[0]))
            x, y = pilot.piece_around(image.shape, spot, rng)
            piece = image[y : y + pilot.SIDE, x : x + pilot.SIDE]
            if n >= len(library):
                keep(unit, "plain", n, piece, (0, 0, 1, 1), path.stem)
                continue
            person, flip = library[n], bool(rng.integers(2))
            for kind, cut in (("tight", person), ("halo", with_halo(person))):
                if kind not in kinds:
                    continue
                planted, box = plant(piece, cut, (spot[0] - x, spot[1] - y), middle / person["unit_median"], flip)
                keep(unit, kind, n, planted, box, path.stem, n, person["unit"])
        print(unit, len(photos), "photos, median size", middle, sum(r["unit"] == unit for r in rows), "pieces", flush=True)
    (out / "items.json").write_text(json.dumps(rows))


def run(detectors, device: str, out, batch: int = 8) -> None:
    """Every detector in a process of its own, up to three tries: another program can crash the GPU for this
    one, and the process does not recover. What was scored before the crash is kept."""
    for name in detectors:
        for _ in range(3):
            if (out / f"scores_{name}.json").exists():
                break
            command = [sys.executable, "-m", "sardrone.planted.flights", "one", name, "--device", device, "--out", str(out), "--batch", str(batch)]
            subprocess.run(command, check=False, cwd=pilot.HERE)
        if not (out / f"scores_{name}.json").exists():
            print(name, "FAILED three times", flush=True)


def run_one(name: str, device: str, out, batch: int) -> None:
    from sardrone.train import tiled

    rows = json.loads((out / "items.json").read_text())
    path, part_done = out / f"scores_{name}.json", out / f"part_{name}.json"
    scores = json.loads(part_done.read_text()) if part_done.exists() else []
    model = pilot.load(name)
    for start in range(len(scores), len(rows), batch):
        part = rows[start : start + batch]
        images = [pilot.read(out / "pieces" / r["file"]) for r in part]
        for row, result in zip(part, pilot.look(model, images, device), strict=True):
            if row["kind"] == "plain":
                scores.append([round(float(s), 5) for s in tiled._person_boxes(result)[1]])
            else:
                scores.append(round(pilot.best_marks(result, row["box"]), 5))
        if start // batch % 50 == 49:
            part_done.write_text(json.dumps(scores))
    path.write_text(json.dumps(scores))
    part_done.unlink(missing_ok=True)
    print(name, "done", flush=True)


def logit(found: float, count: int) -> float:
    p = (found + 0.5) / (count + 1)
    return float(np.log(p / (1 - p)))


def expit(x: float) -> float:
    return float(1 / (1 + np.exp(-x)))


class Scores:
    def __init__(self, out, detector):
        self.rows = json.loads((out / "items.json").read_text())
        self.raw = json.loads((out / f"scores_{detector}.json").read_text())
        self.units = list(dict.fromkeys(r["unit"] for r in self.rows))
        self.by = {}
        for row, value in zip(self.rows, self.raw):
            self.by.setdefault((row["unit"], row["kind"]), []).append((row, value))

    def real(self, unit, cut):
        return np.array([v >= cut for _, v in self.by[unit, "real"]], float)

    def planted(self, unit, cut, kind, without=()):
        return np.array([v >= cut for r, v in self.by[unit, kind] if r["donor_unit"] not in without], float)

    def mean_score(self, unit, cut):
        kept = [s for _, scores in self.by[unit, "plain"] for s in scores if s >= cut]
        return float(np.mean(kept)) if kept else cut


def estimates(s: Scores, unit, homes, cut, kind) -> dict[str, float]:
    real = {h: s.real(h, cut) for h in homes}
    home = float(np.mean([r.mean() for r in real.values()]))
    here = s.planted(unit, cut, kind, without=(unit,))
    shifts = []
    for h in homes:  # people from neither place, planted in both
        a, b = (s.planted(x, cut, kind, without=(unit, h)) for x in (unit, h))
        shifts.append(logit(real[h].sum(), len(real[h])) + logit(a.sum(), len(a)) - logit(b.sum(), len(b)))
    x = np.array([s.mean_score(h, cut) for h in homes])
    y = np.array([r.mean() for r in real.values()])
    slope, start = np.polyfit(x, y, 1) if np.ptp(x) > 1e-6 else (0.0, home)
    return {"home": home, "scores": float(np.clip(slope * s.mean_score(unit, cut) + start, 0, 1)),
            "planted": float(here.mean()), "shift": float(np.mean([expit(v) for v in shifts]))}  # fmt: skip


def count_errors(s: Scores, unit, cut, people: int, draws: int = 400, seed: int = 0) -> float:
    """The plain alternative: label `people` real people of the new flight, taken photo by photo, and count.
    Mean absolute error against the other people of the flight."""
    rng, photos = np.random.default_rng(seed), {}
    for row, value in s.by[unit, "real"]:
        photos.setdefault(row["photo"], []).append(float(value >= cut))
    names, errors = list(photos), []
    for _ in range(draws):
        values = [v for i in rng.permutation(len(names)) for v in photos[names[i]]]
        if len(values) > people:
            errors.append(abs(np.mean(values[:people]) - np.mean(values[people:])))
    return 100 * float(np.mean(errors)) if errors else float("nan")


def report(out, verbose: bool = True) -> None:
    names = [d for d in pilot.DETECTORS if (out / f"scores_{d}.json").exists()]
    data = {d: Scores(out, d) for d in names}
    for cut in pilot.CUTOFFS:
        for kind in ("tight", "halo"):
            errors: dict[str, list] = {}
            counted: dict[int, list] = {n: [] for n in (5, 10, 20, 40)}
            for d, s in data.items():
                for unit in s.units:
                    homes = [h for h in s.units if h != unit and (d, h) not in TRAINED_ON]
                    if (d, unit) in TRAINED_ON:
                        continue
                    truth = s.real(unit, cut).mean()
                    guess = estimates(s, unit, homes, cut, kind)
                    for n, values in counted.items():
                        values.append(count_errors(s, unit, cut, n))
                    for k, v in guess.items():
                        errors.setdefault(k, []).append(100 * (v - truth))
                    if verbose and cut == 0.1 and kind == "tight":
                        print(f"{d:8s} {unit:6s} real {100 * truth:4.0f}  " + "  ".join(f"{k} {100 * v:4.0f}" for k, v in guess.items()))
            print(f"cut-off {cut} {kind}: mean absolute error in points  " + "  ".join(f"{k} {np.abs(v).mean():.1f}" for k, v in errors.items()), f"({len(errors['home'])} cases)", flush=True)
            if kind == "tight":
                print("    by counting on labelled people of the new flight:  " + "  ".join(f"{n} people {np.nanmean(v):.1f}" for n, v in counted.items()), flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("make", "run", "one", "report"))
    parser.add_argument("detectors", nargs="*")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args(argv)
    if args.command == "make":
        make(units(), args.out)
    elif args.command == "run":
        run(args.detectors or pilot.DETECTORS, args.device, args.out, args.batch)
    elif args.command == "one":
        run_one(args.detectors[0], args.device, args.out, args.batch)
    else:
        report(args.out)


if __name__ == "__main__":
    main()
