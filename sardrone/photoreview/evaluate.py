"""How much does the review queue help? Measured on HERIDAL, real drone photos nobody trained on.

    python -m sardrone.photoreview.evaluate val       # pick the detector and the cut-off
    python -m sardrone.photoreview.evaluate test      # the chosen one, on the test photos

Rules, written before any of these numbers were computed:

* Chosen on HERIDAL's own `val` list (155 photos): the detector that marks the most people when the
  cut-off allows 3 flags per photo on average. That cut-off is then used on the test list as it is.
* A flag marks a person when the centre of either box lies inside the other box grown by half its
  size on every side. The reviewer sees a crop around the flag, so a loose fit is enough.
  This is easier than the IoU 0.5 rule of the scorecard; the numbers cannot be compared.
* One flag marks at most one person, the most confident flag first.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERIDAL = ROOT / "data" / "real" / "heridal" / "heridal_keras_retinanet_voc"
CACHE = ROOT / "runs" / "photoreview"
VERSIONS = ("v0", "v4", "v6", "v13")
FLAGS_PER_PHOTO = 3.0


def grown(box, by: float = 0.5):
    x0, y0, x1, y1 = box
    w, h = (x1 - x0) * by, (y1 - y0) * by
    return x0 - w, y0 - h, x1 + w, y1 + h


def centre_in(box, other) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x0, y0, x1, y1 = grown(other)
    return x0 <= cx <= x1 and y0 <= cy <= y1


def marks(flag, person) -> bool:
    return centre_in(flag, person) or centre_in(person, flag)


def match(flags, people) -> list[int | None]:
    """For each flag (most confident first), the index of the person it marks, or None."""
    free, out = set(range(len(people))), []
    for flag in flags:
        near = [k for k in free if marks(flag, people[k])]
        k = min(near, key=lambda k: abs(flag[0] - people[k][0]) + abs(flag[1] - people[k][1]), default=None)
        free.discard(k)
        out.append(k)
    return out


def photos(split: str) -> list[str]:
    return [s.strip() for s in (HERIDAL / "ImageSets" / "Main" / f"{split}.txt").read_text().splitlines() if s.strip()]


def truth(stem: str) -> list[tuple]:
    import xml.etree.ElementTree as ET

    boxes = []
    for item in ET.parse(HERIDAL / "Annotations" / f"{stem}.xml").getroot().findall("object"):
        b = item.find("bndbox")
        boxes.append(tuple(float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")))
    return boxes


def predictions(split: str, version: str, device: str, stems: list[str] | None = None) -> dict[str, dict]:
    """Tiled boxes per photo, cached. `stems`: the photos, if `split` is not one of HERIDAL's own lists."""
    from PIL import Image

    from sardrone.photoreview.scan import load_model, find_people

    path = CACHE / f"heridal_{split}_{version}.json"
    if path.exists():
        return json.loads(path.read_text())
    model, out, start = load_model(version), {}, time.perf_counter()
    for stem in stems or photos(split):
        with Image.open(HERIDAL / "JPEGImages" / f"{stem}.jpg") as image:
            boxes, scores = find_people(model, image.convert("RGB"), device)
        out[stem] = {"boxes": boxes, "scores": scores}
    print(f"{version} {split}: {(time.perf_counter() - start) / len(out):.2f} s per photo", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def cutoff_for(pred: dict, flags_per_photo: float) -> float:
    scores = np.sort(np.concatenate([p["scores"] for p in pred.values()]))[::-1]
    keep = int(flags_per_photo * len(pred))
    return float(scores[min(keep, len(scores)) - 1])


def score(pred: dict, cutoff: float, truth_of=None) -> dict:
    """Totals at one cut-off, and per photo for the bootstrap. `truth(stem)`: the people in a photo."""
    rows = []
    for stem, p in pred.items():
        people = (truth_of or truth)(stem)
        flags = [b for b, s in zip(p["boxes"], p["scores"]) if s >= cutoff]
        found = sum(k is not None for k in match(flags, people))
        rows.append((len(people), found, len(flags)))
    r = np.array(rows, dtype=float)
    draw = np.random.default_rng(0).integers(0, len(r), (2000, len(r)))
    share = r[draw, 1].sum(1) / np.maximum(r[draw, 0].sum(1), 1)
    with_people = r[:, 0] > 0
    return {"photos": len(r), "people": int(r[:, 0].sum()), "marked": int(r[:, 1].sum()), "share": r[:, 1].sum() / r[:, 0].sum(),
            "low": float(np.percentile(share, 2.5)), "high": float(np.percentile(share, 97.5)), "flags": int(r[:, 2].sum()),
            "flags_per_photo": r[:, 2].mean(), "wrong": int((r[:, 2] - r[:, 1]).sum()),
            "photos_with_people": int(with_people.sum()), "of_those_flagged_right": int((r[with_people, 1] > 0).sum()),
            "photos_without_flags": int((r[:, 2] == 0).sum()),
            "people_in_photos_without_flags": int(r[r[:, 2] == 0, 0].sum())}  # fmt: skip


def main(argv=None) -> None:
    from sardrone.photoreview.scan import CUTOFF, VERSION

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("split", choices=("val", "test"))
    parser.add_argument("--device", default="mps")
    args = parser.parse_args(argv)
    if args.split == "val":
        for v in VERSIONS:
            pred = predictions("val", v, args.device)
            for n in (1.0, FLAGS_PER_PHOTO, 10.0):
                cut = cutoff_for(pred, n)
                s = score(pred, cut)
                print(f"{v:4s} {n:4.0f} flags per photo: cut-off {cut:.4f}, people marked {s['marked']} of {s['people']} ({s['share']:.1%})")
    else:
        print(json.dumps({"version": VERSION, "cutoff": CUTOFF, **score(predictions("test", VERSION, args.device), CUTOFF)}, indent=1))


if __name__ == "__main__":
    main()
