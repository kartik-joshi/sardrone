"""Train the photo review's detector on real HERIDAL photos, without the test photos' flights.

    python -m sardrone.photoreview.real export    # runs/exports/heridal-real
    python -m sardrone.photoreview.real train v19 # from the pretrained YOLO11n
    python -m sardrone.photoreview.real train v20 # from v6 (simulation and SARD photos)
    python -m sardrone.photoreview.real val       # choose
    python -m sardrone.photoreview.real test      # not any more, see below

HERIDAL's own lists put photos of the same flight in training and test: for most test places a
training photo was taken from the very same spot. A detector trained on the whole list would be
tested on ground and people it has seen. So:

* A training or validation photo is LEFT OUT when it was taken within 1 km of a test photo. If one
  of the two has no GPS position, when both were taken on the same day; if one has no date either,
  when both have the same place code.
* Of what is left, the places in VAL_PLACES are for validation and the others for training.

Rules, written before either detector was trained:

1. Two candidates, one run each: v19 and v20, same photos and settings (CONFIG).
2. Chosen on the new validation photos: of v0, v19 and v20, the one that marks the most people at
   3 flags per photo (sardrone.photoreview.evaluate).
3. If that is v0, the demo stays as it is and no test number is computed.
4. Otherwise the chosen one is run once on the 101 test photos. MAIN RESULT: people marked when it
   may raise as many flags as v0 did there (215), minus v0's 126, with a paired bootstrap over
   photos. The demo changes detector only if the 95 % interval is above zero. Also reported: its
   result at the validation cut-off, and the main result by place code.

CHANGED on 8 December 2026, before v19 or v20 had finished: rules 2 to 4 are replaced by those in
`larger.py`, which add a third candidate. Do not run `test` here; use the one there.

Not covered: v0's 126 was known when this was written. Photos of one flight resemble each other, so
the interval, which treats photos as independent, is too narrow.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from sardrone.photoreview import evaluate
from sardrone.photoreview.photo import position, taken_at

ROOT = Path(__file__).resolve().parents[2]
EXPORT = ROOT / "runs" / "exports" / "heridal-real"
VAL_PLACES = ("GOR", "RAK")
NEAR_M = 1000.0
CONFIG = {"epochs": 20, "flipud": 0.5}  # seen from above, upside down is as likely; the rest as for every version
BASE = {"v19": None, "v20": "v6"}
VISIBLE = 0.5  # a person cut by a tile's edge is a label when at least this much of the box is inside
SEED = 51


def metres(a, b) -> float:
    return 111_320 * math.hypot(a[0] - b[0], (a[1] - b[1]) * math.cos(math.radians(a[0])))


def shares_flight(photo: dict, test: dict) -> bool:
    """Each: {"place": code, "where": (lat, lon) or None, "day": "2018-01-07" or None}."""
    if photo["where"] and test["where"]:
        return metres(photo["where"], test["where"]) < NEAR_M
    if photo["day"] and test["day"]:
        return photo["day"] == test["day"]
    return photo["place"] == test["place"]


def about(stem: str) -> dict:
    from PIL import Image

    with Image.open(evaluate.HERIDAL / "JPEGImages" / f"{stem}.jpg") as image:
        exif = image.getexif()
    return {"place": stem.split("_")[1], "where": position(exif), "day": (taken_at(exif) or "")[:10] or None}


def split() -> dict[str, list[str]]:
    test = [about(s) for s in evaluate.photos("test")]
    out = {"train": [], "val": [], "left_out": []}
    for stem in sorted(evaluate.photos("train") + evaluate.photos("val")):
        a = about(stem)
        out["left_out" if any(shares_flight(a, t) for t in test) else "val" if a["place"] in VAL_PLACES else "train"].append(stem)
    return out


def labels_in(tile, people) -> list[tuple]:
    """People's boxes inside the tile, cut at its edges, as YOLO wants them: centre and size, 0 to 1."""
    x0, y0, x1, y1 = tile
    out = []
    for a, b, c, d in people:
        a2, b2, c2, d2 = max(a, x0), max(b, y0), min(c, x1), min(d, y1)
        if c2 > a2 and d2 > b2 and (c2 - a2) * (d2 - b2) >= VISIBLE * (c - a) * (d - b):
            out.append(((a2 + c2 - 2 * x0) / 2 / (x1 - x0), (b2 + d2 - 2 * y0) / 2 / (y1 - y0), (c2 - a2) / (x1 - x0), (d2 - b2) / (y1 - y0)))
    return out


def export() -> dict:
    """What the detector sees in use: the whole photo and full-size tiles. Every tile with a person, and as many without."""
    from PIL import Image

    from sardrone.batch import git_commit
    from sardrone.train.tiled import tile_grid

    if EXPORT.exists():
        raise FileExistsError(f"{EXPORT} exists")
    parts, digest = split(), hashlib.sha256()
    record = {"name": EXPORT.name, "classes": ["person"], "splits": {}, "left_out_photos": len(parts["left_out"])}
    for name in ("train", "val"):
        with_people, without, boxes = [], [], 0
        for stem in parts[name]:
            people = evaluate.truth(stem)
            with Image.open(evaluate.HERIDAL / "JPEGImages" / f"{stem}.jpg") as image:
                size = image.size
            whole = (0, 0, *size)
            with_people.append((stem, whole, labels_in(whole, people)))  # whole photos, also the empty ones
            for tile in tile_grid(*size):
                labels = labels_in(tile, people)
                # a tile with only a sliver of a person is neither: it would teach that an arm is background
                touched = any(min(c, tile[2]) > max(a, tile[0]) and min(d, tile[3]) > max(b, tile[1]) for a, b, c, d in people)
                if labels:
                    with_people.append((stem, tile, labels))
                elif not touched:
                    without.append((stem, tile, []))
        tiles = sum(1 for _, t, _ in with_people if t[2] - t[0] <= 1280)
        chosen = with_people + random.Random(SEED).sample(without, min(tiles, len(without)))
        (EXPORT / "images" / name).mkdir(parents=True)
        (EXPORT / "labels" / name).mkdir(parents=True)
        chosen.sort(key=lambda c: c[:2])
        opened, image = None, None
        for stem, tile, labels in chosen:
            if stem != opened:
                opened, image = stem, Image.open(evaluate.HERIDAL / "JPEGImages" / f"{stem}.jpg").convert("RGB")
            piece = image.crop(tile)
            if max(piece.size) > 1280:
                piece.thumbnail((1280, 1280))
            file = f"{stem}_{tile[0]}_{tile[1]}_{tile[2] - tile[0]}"
            text = "".join(f"0 {a:.6f} {b:.6f} {c:.6f} {d:.6f}\n" for a, b, c, d in labels)
            piece.save(EXPORT / "images" / name / f"{file}.jpg", quality=92)
            (EXPORT / "labels" / name / f"{file}.txt").write_text(text)
            digest.update(f"{name}/{file}\n{text}".encode())
            boxes += len(labels)
        record["splits"][name] = {"images": len(chosen), "boxes": boxes, "empty_images": sum(not c[2] for c in chosen),
                                  "photos": len(parts[name]), "people": sum(len(evaluate.truth(s)) for s in parts[name])}  # fmt: skip
    (EXPORT / "dataset.yaml").write_text(f"path: {EXPORT}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n")
    commit, dirty = git_commit()
    record |= {"hash": digest.hexdigest()[:16], "commit": commit, "dirty": dirty,
               "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}  # fmt: skip
    (EXPORT / "split.json").write_text(json.dumps(parts, indent=1))
    (EXPORT / "export.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def train(version: str, resume: bool) -> dict:
    from sardrone.batch import git_commit
    from sardrone.train import train as t

    base = BASE[version] and json.loads((ROOT / "runs" / "train" / BASE[version] / "run.json").read_text())["weights"]
    return t.train(EXPORT, version, t.TrainConfig(**CONFIG), commit=git_commit(), resume=resume, base=base)


def validate(device: str) -> None:
    stems = json.loads((EXPORT / "split.json").read_text())["val"]
    for v in ("v0", *BASE):
        pred = evaluate.predictions("clean-val", v, device, stems)
        for n in (1.0, evaluate.FLAGS_PER_PHOTO, 10.0):
            cut = evaluate.cutoff_for(pred, n)
            s = evaluate.score(pred, cut)
            print(f"{v:4s} {n:4.0f} flags per photo: cut-off {cut:.4f}, people marked {s['marked']} of {s['people']} ({s['share']:.1%})", flush=True)


def marked_per_photo(pred: dict, cutoff: float) -> np.ndarray:
    return np.array([sum(k is not None for k in evaluate.match([b for b, s in zip(p["boxes"], p["scores"]) if s >= cutoff], evaluate.truth(stem)))
                     for stem, p in pred.items()], dtype=float)  # fmt: skip


def test(version: str, cutoff: float, device: str) -> dict:
    old, new = (evaluate.predictions("test", v, device) for v in ("v0", version))
    return compare(version, new, cutoff, old)


def compare(version: str, new: dict, cutoff: float, old: dict, v0_cutoff: float = 0.1241) -> dict:
    if list(old) != list(new):
        raise ValueError("the two runs cover different photos")
    flags = sum(s >= v0_cutoff for p in old.values() for s in p["scores"])
    same = evaluate.cutoff_for(new, flags / len(new) + 1e-9)
    a, b = marked_per_photo(old, v0_cutoff), marked_per_photo(new, same)
    draw = np.random.default_rng(0).integers(0, len(a), (10_000, len(a)))
    gain = (b - a)[draw].sum(1)
    places: dict[str, list] = {}
    for stem, x, y in zip(old, a, b):
        row = places.setdefault(stem.split("_")[1], [0, 0, 0])
        row[0], row[1], row[2] = row[0] + len(evaluate.truth(stem)), row[1] + int(x), row[2] + int(y)
    return {"version": version, "flags": int(flags), "cutoff_same_flags": same, "v0_marked": int(a.sum()), "marked": int(b.sum()),
            "gain": int((b - a).sum()), "gain_low": float(np.percentile(gain, 2.5)), "gain_high": float(np.percentile(gain, 97.5)),
            "by_place (people, v0, new)": places, "at_validation_cutoff": {"cutoff": cutoff, **evaluate.score(new, cutoff)}}  # fmt: skip


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("export")
    t = commands.add_parser("train")
    t.add_argument("version", choices=list(BASE))
    t.add_argument("--resume", action="store_true")
    commands.add_parser("val")
    e = commands.add_parser("test")
    e.add_argument("version", choices=list(BASE))
    e.add_argument("cutoff", type=float, help="from the validation photos, at 3 flags per photo")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args(argv)
    if args.command == "val":
        return validate(args.device)
    result = export() if args.command == "export" else train(args.version, args.resume) if args.command == "train" else test(args.version, args.cutoff, args.device)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
