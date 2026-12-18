"""A larger detector for the photo review: YOLO26 s or m, trained on enlarged pieces of real photos.

    python -m sardrone.photoreview.larger untrained   # as downloaded: which of the two to train
    python -m sardrone.photoreview.larger export      # runs/exports/heridal-crops
    python -m sardrone.photoreview.larger rate m      # the learning rate
    python -m sardrone.photoreview.larger train m     # v21
    python -m sardrone.photoreview.larger val         # choose among all
    python -m sardrone.photoreview.larger test NAME CUTOFF   # once

Photos, and which of them are left out, are those of `real.py`. New here: the detector sees the photo
enlarged 1.25 times (tiles of 1024 px shown at 1280), in training (pieces of 512 px shown at 640) and
in use. The idea is from github.com/sals121/rescuelens; the code is not.

Rules, written before any YOLO26 number was computed and before v19 and v20 had finished. They REPLACE
rules 2 to 4 of `real.py`, so that the test photos are still used for one new detector only:

1. YOLO26s and YOLO26m as downloaded, enlarged tiles plus the whole photo, on the 222 validation
   photos. The one that marks more people at 3 flags per photo is trained, once (v21, CONFIG); on a
   tie, the smaller one.
2. Chosen on the same photos by the same measure: v0, v19 and v20 as `real.py` runs them, v21 with
   enlarged tiles plus the whole photo, and v21 with enlarged tiles only.
3. If v0 wins, no test number is computed. If the winner is clearly short of the target on the
   validation photos we may train again (other photos, the other size) BEFORE any test run, and say so.
4. The winner is run once on the 101 test photos. The demo changes detector only if it marks more
   people than v0 with v0's 215 flags and the 95 % interval is above zero (`real.compare`).
5. TARGET for showing it to a rescue team: at least 68 % of the people marked while at least 59 % of
   the flags are right, about what the AIR paper (arXiv 2111.09406) gives for an average human
   reviewer, by a different matching rule. Read off the test photos at the cut-off that marks the
   most people with 59 % right, so slightly flattering; the result at the validation cut-off is
   reported next to it.

ADDED on 8 December 2026, after rule 1's numbers were seen (people marked at 3 flags per photo: YOLO26s
179 of 189, YOLO26m 180, v0 75) and before v21 was trained or any new detector was run on the test
photos: YOLO26s and YOLO26m as downloaded are candidates in rule 2 too. Training may make them worse.

CHANGED the same evening: the first v21 (YOLO26m, learning rate 0.001, 40 epochs) was stopped in epoch
9, when its loss became NaN. It had been getting worse than the untrained model from the start: the
training loss rose with the learning rate. Gradients on the Apple GPU and the CPU agree, so the rate
was the suspect. Now `rate` trains YOLO26m for 3 epochs at each of RATES, and the one with the higher
best mAP50 on the validation pieces is used for the new v21, 20 epochs. v21 was not scored on whole
photos before this change, and no new detector was run on the test photos.

The second trial (2e-5) was cut off after its first epoch by a crash of the Mac's GPU that started in
another program. It was not repeated: that epoch's mAP50, 0.719, was already above the best of the
three at 1e-4, 0.624 (untrained: 0.696), so the rule above gives 2e-5 whatever the other epochs had
been. v21 is resumed from its last finished epoch if the same happens to it.

RESULT, 9 December 2026. Validation (189 people, 3 flags per photo): v21 181, YOLO26m 180, v21-tiles
180, YOLO26s 179, v20 128, v19 114, v0 75. v21 was run once on the test photos (337 people) at its
validation cut-off 0.1613: 274 marked (81 %, 95 % interval 76 to 86 %) with 476 flags, 58 % right.
Rule 5 reading: 272 marked (81 %) at cut-off 0.184 with 456 flags, 60 % right, so the target is met;
the stretch goal of 85 % is not. With v0's 215 flags: 187 marked against v0's 126, gain 61 (26 to 99).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone

from sardrone.photoreview import evaluate, real
from sardrone.train.train import TrainConfig

ROOT = real.ROOT
EXPORT = ROOT / "runs" / "exports" / "heridal-crops"
PRETRAINED = ROOT / "runs" / "pretrained"
VERSION = "v21"
ENLARGED = ("yolo26s", "yolo26m", VERSION, f"{VERSION}-tiles")
TILE, SHOWN, OVERLAP = 1024, 1280, 208
PIECE = 512
RATES = (1e-4, 2e-5)
PER_PERSON, EMPTY_PER_PIECE = 2, 3  # stones and bushes are what the detector confuses with people: show it many
TARGET_FOUND, TARGET_RIGHT = 0.68, 0.59


@dataclass
class Config(TrainConfig):
    epochs: int = 20
    imgsz: int = 640
    batch: int = 8  # 16 of the m size may not fit in 32 GB; the library adds up batches to 64 either way
    optimizer: str = "AdamW"
    lr0: float = 0.0001
    lrf: float = 0.01  # the last epoch's rate, as a share of lr0
    warmup_epochs: float = 1.0
    warmup_bias_lr: float = 0.0  # what the library uses when it chooses AdamW itself
    flipud: float = 0.5
    close_mosaic: int = 5


def find_people(model, image, device: str, whole: bool = True):
    from sardrone.train import tiled
    from sardrone.train.predict import MAX_BOXES, MIN_CONFIDENCE

    def run(picture):
        result = model.predict(picture, imgsz=SHOWN, device=device, conf=MIN_CONFIDENCE, max_det=MAX_BOXES, verbose=False)[0]
        return tiled._person_boxes(result)

    boxes, scores = run(image) if whole else ([], [])
    for tile in tiled.tile_grid(*image.size, TILE, OVERLAP):
        x, y = tile[:2]
        local, local_scores = run(image.crop(tile))
        placed = [(a + x, b + y, c + x, d + y) for a, b, c, d in local]
        for box, score, keep in zip(placed, local_scores, tiled.keep_off_inner_edges(placed, tile, *image.size)):
            if keep:
                boxes.append(box)
                scores.append(score)
    return tiled.merge(boxes, scores)


def predictions(split: str, name: str, device: str, stems: list[str]) -> dict[str, dict]:
    """`name`: yolo26s, yolo26m or v21, with "-tiles" after it to leave out the whole photo."""
    from PIL import Image

    from sardrone.photoreview.scan import load_model

    path = evaluate.CACHE / f"heridal_{split}_{name}_enlarged.json"
    if path.exists():
        return json.loads(path.read_text())
    weights = name.removesuffix("-tiles")
    model = load_model(weights if weights == VERSION else str(PRETRAINED / f"{weights}.pt"))
    out, start = {}, time.perf_counter()
    for n, stem in enumerate(stems):
        with Image.open(evaluate.HERIDAL / "JPEGImages" / f"{stem}.jpg") as image:
            boxes, scores = find_people(model, image.convert("RGB"), device, whole=not name.endswith("-tiles"))
        out[stem] = {"boxes": boxes, "scores": scores}
        if n % 20 == 0:
            print(f"{name}: {n + 1} of {len(stems)}, {(time.perf_counter() - start) / (n + 1):.1f} s per photo", flush=True)
    path.write_text(json.dumps(out))
    return out


def clean_val() -> list[str]:
    return json.loads((real.EXPORT / "split.json").read_text())["val"]


def report(name: str, pred: dict) -> int:
    for n in (1.0, 10.0, evaluate.FLAGS_PER_PHOTO):
        cut = evaluate.cutoff_for(pred, n)
        s = evaluate.score(pred, cut)
        print(f"{name:12s} {n:4.0f} flags per photo: cut-off {cut:.4f}, people marked {s['marked']} of {s['people']} ({s['share']:.1%})", flush=True)
    print(f"{name:12s} most people with {TARGET_RIGHT:.0%} of flags right: {at_precision(pred)}", flush=True)
    return s["marked"]


def at_precision(pred: dict, right: float = TARGET_RIGHT, truth_of=None) -> dict:
    """The cut-off that marks the most people while at least `right` of the flags mark one."""
    flags, people = [], 0
    for stem, p in pred.items():
        truth = (truth_of or evaluate.truth)(stem)
        people += len(truth)
        flags += [(s, k is not None) for s, k in zip(p["scores"], evaluate.match(p["boxes"], truth))]
    flags.sort(key=lambda f: -f[0])
    best, marked = {"cutoff": None, "marked": 0, "flags": 0}, 0
    for n, (score, hit) in enumerate(flags, 1):
        marked += hit
        last_of_score = n == len(flags) or flags[n][0] < score
        if last_of_score and marked > best["marked"] and marked / n >= right:
            best = {"cutoff": score, "marked": marked, "flags": n}
    return best | {"people": people, "share": round(best["marked"] / max(people, 1), 3)}


def untrained(device: str) -> str:
    marked = {size: report(f"yolo26{size}", predictions("clean-val", f"yolo26{size}", device, clean_val())) for size in "sm"}
    chosen = "m" if marked["m"] > marked["s"] else "s"
    (evaluate.CACHE / "larger_choice.txt").write_text(chosen + "\n")
    return chosen


def pieces(stem: str, size, people, rng: random.Random) -> tuple[list, list]:
    """Pieces with people, at random places around each, and candidates without any."""
    w, h = size
    touched = lambda t: any(min(c, t[2]) > max(a, t[0]) and min(d, t[3]) > max(b, t[1]) for a, b, c, d in people)  # noqa: E731

    def start(low, high, length):  # so that low..high is inside the piece, and the piece inside the photo
        first, last = max(0, int(high) + 1 - PIECE), min(int(low), length - PIECE)
        return rng.randint(first, last) if first <= last else max(0, min(int((low + high - PIECE) / 2), length - PIECE))

    with_people, without = [], []
    for a, b, c, d in people:
        for _ in range(PER_PERSON):
            x, y = start(a, c, w), start(b, d, h)
            tile = (x, y, x + PIECE, y + PIECE)
            labels = real.labels_in(tile, people)
            if labels:
                with_people.append((stem, tile, labels))
    for _ in range(40):
        x, y = rng.randint(0, w - PIECE), rng.randint(0, h - PIECE)
        tile = (x, y, x + PIECE, y + PIECE)
        if not touched(tile):
            without.append((stem, tile, []))
    return with_people, without


def export() -> dict:
    from PIL import Image

    from sardrone.batch import git_commit

    if EXPORT.exists():
        raise FileExistsError(f"{EXPORT} exists")
    parts, digest, rng = json.loads((real.EXPORT / "split.json").read_text()), hashlib.sha256(), random.Random(real.SEED)
    record = {"name": EXPORT.name, "classes": ["person"], "splits": {}, "left_out_photos": len(parts["left_out"])}
    for name in ("train", "val"):
        with_people, without = [], []
        for stem in parts[name]:
            with Image.open(evaluate.HERIDAL / "JPEGImages" / f"{stem}.jpg") as image:
                size = image.size
            a, b = pieces(stem, size, evaluate.truth(stem), rng)
            with_people += a
            without += b
        empty = rng.sample(without, min(EMPTY_PER_PIECE * len(with_people), len(without)))
        chosen = list({c[:2]: c for c in with_people + empty}.values())  # the same piece is written once
        chosen.sort(key=lambda c: c[:2])
        for kind in ("images", "labels"):
            (EXPORT / kind / name).mkdir(parents=True)
        opened, picture = None, None
        for stem, tile, labels in chosen:
            if stem != opened:
                opened, picture = stem, Image.open(evaluate.HERIDAL / "JPEGImages" / f"{stem}.jpg").convert("RGB")
            file = f"{stem}_{tile[0]}_{tile[1]}"
            text = "".join(f"0 {a:.6f} {b:.6f} {c:.6f} {d:.6f}\n" for a, b, c, d in labels)
            picture.crop(tile).save(EXPORT / "images" / name / f"{file}.jpg", quality=95)
            (EXPORT / "labels" / name / f"{file}.txt").write_text(text)
            digest.update(f"{name}/{file}\n{text}".encode())
        record["splits"][name] = {"images": len(chosen), "boxes": sum(len(c[2]) for c in chosen), "empty_images": sum(not c[2] for c in chosen),
                                  "photos": len(parts[name])}  # fmt: skip
    (EXPORT / "dataset.yaml").write_text(f"path: {EXPORT}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n")
    commit, dirty = git_commit()
    record |= {"hash": digest.hexdigest()[:16], "commit": commit, "dirty": dirty,
               "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}  # fmt: skip
    (EXPORT / "export.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def train(size: str, resume: bool) -> dict:
    from sardrone.batch import git_commit
    from sardrone.train import train as t

    lr0 = json.loads((evaluate.CACHE / "larger_rate.json").read_text())["chosen"]
    return t.train(EXPORT, VERSION, Config(lr0=lr0), commit=git_commit(), resume=resume, base=str(PRETRAINED / f"yolo26{size}.pt"))


def rate(size: str, device: str) -> dict:
    """Short trials at a constant learning rate, next to the untrained model on the same pieces."""
    import csv
    import os

    from sardrone.batch import git_commit
    from sardrone.train import train as t

    os.environ.setdefault("YOLO_OFFLINE", "true")
    from ultralytics import YOLO

    base = str(PRETRAINED / f"yolo26{size}.pt")
    before = YOLO(base).val(data=str(EXPORT / "dataset.yaml"), imgsz=640, batch=8, device=device, classes=[0], plots=False, verbose=False,
                            project=str(t.DEFAULT_TRAIN_ROOT), name="v21_untrained", exist_ok=True)  # fmt: skip
    out = {"untrained": round(float(before.box.map50), 4)}
    print(out, flush=True)
    for lr0 in RATES:
        name = f"{VERSION}_rate_{lr0:g}"
        t.train(EXPORT, name, Config(epochs=3, lr0=lr0, lrf=1.0, close_mosaic=0, device=device), commit=git_commit(), base=base)
        with open(t.DEFAULT_TRAIN_ROOT / name / "results.csv", newline="") as f:
            out[f"{lr0:g}"] = [float({k.strip(): v for k, v in row.items()}["metrics/mAP50(B)"]) for row in csv.DictReader(f)]
        print(out, flush=True)
    out["chosen"] = max(RATES, key=lambda lr0: max(out[f"{lr0:g}"]))
    (evaluate.CACHE / "larger_rate.json").write_text(json.dumps(out))
    return out


def validate(device: str) -> None:
    stems = clean_val()
    for v in ("v0", *real.BASE):
        report(v, evaluate.predictions("clean-val", v, device, stems))
    for name in ENLARGED:
        report(name, predictions("clean-val", name, device, stems))


def test(name: str, cutoff: float, device: str) -> dict:
    earlier = [p.name for p in evaluate.CACHE.glob("heridal_test_*.json") if p.name != "heridal_test_v0.json" and f"_{name}" not in p.name]
    if earlier:
        raise RuntimeError(f"the test photos were already used for another detector: {earlier}")
    stems = evaluate.photos("test")
    new = predictions("test", name, device, stems) if name in ENLARGED else evaluate.predictions("test", name, device)
    return real.compare(name, new, cutoff, evaluate.predictions("test", "v0", device)) | {"target": at_precision(new)}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="mps")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("untrained", "export", "val"):
        commands.add_parser(name)
    commands.add_parser("rate").add_argument("size", choices=("s", "m"))
    t = commands.add_parser("train")
    t.add_argument("size", choices=("s", "m"))
    t.add_argument("--resume", action="store_true")
    e = commands.add_parser("test")
    e.add_argument("name", choices=(*real.BASE, *ENLARGED))
    e.add_argument("cutoff", type=float, help="from the validation photos, at 3 flags per photo")
    args = parser.parse_args(argv)
    if args.command == "val":
        return validate(args.device)
    if args.command == "rate":
        return print(json.dumps(rate(args.size, args.device)))
    if args.command == "untrained":
        return print("to train: yolo26" + untrained(args.device))
    result = export() if args.command == "export" else train(args.size, args.resume) if args.command == "train" else test(args.name, args.cutoff, args.device)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
