"""Does the photo review's detector hold up on other cameras? Two sets nobody here trained on.

    python -m sardrone.photoreview.cameras run       # all three detectors on both sets, cached
    python -m sardrone.photoreview.cameras report    # the numbers, as the rules below say

Rules, written and committed on 9 December 2026 before any detector was run on these photos with
the enlarged view (v0 was scored on both sets earlier, by mAP with other cut-offs, see README):

1. Sets. WiSARD: the colour photos of one real search flight at Mt Erie, USA (University of
   Washington), 264 photos of 3840 x 2160 with 1,022 people. SARD: 1,983 frames of 1920 x 1080
   from drone video in Croatia (Sambolek and Ivasic-Kos), 6,532 people, 2 frames without anyone. Other cameras, other
   places and other heights than HERIDAL. Nobody trained v21 or YOLO26m on them.
2. Detectors, each as the photo review runs it: v21 at the demo's cut-off 0.1613 (enlarged view);
   YOLO26m as published at its own validation cut-off 0.0463 (enlarged view); v0, the earlier demo
   detector, at 0.1241 (tiles of 1280). The cut-offs come from HERIDAL and are not changed here:
   that is what a team would get with its own drone.
3. Reported for each set and detector: people marked, the share of flags that mark a person, and
   the 95 % interval by resampling photos; and, as for the HERIDAL test, the reading at the
   cut-off that marks the most people with 59 % of flags right (flattering, as it is chosen on the
   same photos). Matching as in `evaluate.py`.
4. Run once. The numbers are reported whatever they are. No detector, view or cut-off is chosen on
   them; if one ever is, these sets stop being unseen and we say so.
5. Caveats fixed now: both sets have people in almost every photo, so they say nothing about wrong
   flags on empty ground. Frames of one flight or one video are alike, so the intervals are too
   narrow. Thermal photos are left out: the detectors only learned colour.

RESULT, 9 December 2026 (people marked at the HERIDAL cut-off; share of flags right; 95 % interval):

    WiSARD, 1,022 people   v21 741 (73 %, 69-76), 77 % right   YOLO26m 816 (80 %, 76-83), 77 % right   v0 495 (48 %), 82 % right
    SARD, 6,532 people     v21 4,024 (62 %, 60-63), 79 % right YOLO26m 5,202 (80 %, 78-81), 83 % right v0 3,610 (55 %), 90 % right

At 59 % of flags right: WiSARD v21 89 %, YOLO26m 87 %, v0 60 %; SARD v21 70 %, YOLO26m 85 %, v0 70 %.
ADDED after these numbers, not in the rules: with v21's number of flags, YOLO26m marks 54 more people
on WiSARD (interval 5 to 102) and 738 more on SARD (648 to 826, too narrow, see 5). Training on
HERIDAL helped on HERIDAL and cost on other cameras.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from functools import cache
from pathlib import Path

from sardrone.photoreview import evaluate, larger

ROOT = evaluate.ROOT
WISARD = ROOT / "data" / "real" / "wisard" / "sample" / "210417_MtErie_Enterprise_VIS_0003"
SARD = ROOT / "data" / "real" / "sard" / "SARD"
DETECTORS = {"v21": 0.1613, "yolo26m": 0.0463, "v0": 0.1241}


@cache
def _sard_people() -> dict[str, list[tuple]]:
    out: dict[str, list[tuple]] = {}
    with open(SARD / "sard_person_labels.csv", newline="") as f:
        for row in csv.DictReader(f):
            out.setdefault(Path(row["filename"]).stem, []).append(tuple(float(row[k]) for k in ("xmin", "ymin", "xmax", "ymax")))
    return out


def photos(name: str) -> dict[str, Path]:
    folder, suffix = (WISARD, ".jpeg") if name == "wisard" else (SARD, ".jpg")
    return {p.stem: p for p in sorted(folder.glob(f"*{suffix}"))}


def truth(name: str, stem: str, size=None) -> list[tuple]:
    if name == "sard":
        return _sard_people().get(stem, [])
    width, height = size or (3840, 2160)
    label = WISARD / f"{stem}.txt"
    boxes = []
    for line in label.read_text().splitlines() if label.exists() else []:
        if line.strip():
            _, cx, cy, w, h = (float(v) for v in line.split())
            boxes.append(((cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height))
    return boxes


def predictions(name: str, detector: str, device: str) -> dict[str, dict]:
    from PIL import Image

    from sardrone.photoreview.scan import find_people, load_model

    path = evaluate.CACHE / f"cameras_{name}_{detector}.json"
    if path.exists():
        return json.loads(path.read_text())
    model, out, start = load_model(detector), {}, time.perf_counter()
    for n, (stem, file) in enumerate(photos(name).items()):
        with Image.open(file) as image:
            if name == "wisard" and image.size != (3840, 2160):
                raise ValueError(f"{file.name}: {image.size}, not the size the labels assume")
            out[stem] = dict(zip(("boxes", "scores"), find_people(model, image.convert("RGB"), device, detector != "v0")))
        if n % 100 == 0:
            print(f"{name} {detector}: {n + 1} of {len(photos(name))}, {(time.perf_counter() - start) / (n + 1):.1f} s per photo", flush=True)
    path.write_text(json.dumps(out))
    return out


def report(name: str, detector: str, device: str) -> dict:
    pred, of = predictions(name, detector, device), (lambda stem: truth(name, stem))
    cutoff = DETECTORS[detector]
    s = evaluate.score(pred, cutoff, truth_of=of)
    return {"set": name, "detector": detector, "cutoff": cutoff, "marked": s["marked"], "people": s["people"],
            "share": round(s["share"], 3), "low": round(s["low"], 3), "high": round(s["high"], 3), "flags": s["flags"],
            "right": round((s["flags"] - s["wrong"]) / max(s["flags"], 1), 3), "photos": s["photos"],
            "photos_without_flags": s["photos_without_flags"], "at_59": larger.at_precision(pred, truth_of=of)}  # fmt: skip


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="mps")
    parser.add_argument("command", choices=("run", "report"))
    args = parser.parse_args(argv)
    for name in ("wisard", "sard"):
        for detector in DETECTORS:
            if args.command == "run":
                predictions(name, detector, args.device)
            else:
                print(json.dumps(report(name, detector, args.device)), flush=True)


if __name__ == "__main__":
    main()
