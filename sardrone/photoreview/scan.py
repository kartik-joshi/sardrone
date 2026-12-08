"""Look through a folder of drone photos and list what might be a person.

The photos are only read. Everything goes into the review folder: `review.json` and small crops.
Scanning again adds new photos (the next memory card) and keeps every decision already made.
"""

from __future__ import annotations

import json
from pathlib import Path

from sardrone.photoreview.photo import find_others, find_photos, position, taken_at
from sardrone.photoreview.review import Review

ROOT = Path(__file__).resolve().parents[2]
VERSION, CUTOFF = "v0", 0.1241  # chosen on HERIDAL val by the rule in sardrone.photoreview.evaluate
CROP_PX = 320  # side of the square shown to the reviewer, in photo pixels (larger for a large box)


def load_model(version_or_weights: str):
    from ultralytics import YOLO

    run = ROOT / "runs" / "train" / version_or_weights / "run.json"
    if run.exists():
        return YOLO(json.loads(run.read_text())["weights"])
    if not Path(version_or_weights).exists():
        raise FileNotFoundError(f"no trained detector {version_or_weights!r}: neither {run} nor a weights file")
    return YOLO(version_or_weights)


def find_people(model, image, device: str):
    """(boxes, scores), most confident first, in pixels of the full-size photo."""
    from sardrone.train.tiled import predict_image

    return predict_image(model, image, imgsz=1280, device=device)


def best_device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "0" if torch.cuda.is_available() else "cpu"


def crop_around(image, box, side: int = CROP_PX):
    """A square around the box, moved (not shrunk) to stay inside the photo."""
    width, height = image.size
    side = int(min(max(side, 2 * max(box[2] - box[0], box[3] - box[1])), width, height))
    x = int(min(max((box[0] + box[2] - side) / 2, 0), width - side))
    y = int(min(max((box[1] + box[3] - side) / 2, 0), height - side))
    return image.crop((x, y, x + side, y + side)), (x, y, side)


def check_folders(folder: Path, out: Path) -> tuple[Path, Path]:
    folder, out = Path(folder).resolve(), Path(out).resolve()
    if not folder.is_dir():
        raise FileNotFoundError(f"no such folder: {folder}")
    if out == folder or folder in out.parents:
        raise ValueError("keep the review folder outside the photo folder, so the photos stay as they are")
    return folder, out


def scan(folder: Path, out: Path, detect, *, cutoff: float, detector: str, log=print) -> Review:
    """`detect(image) -> (boxes, scores)`. One unreadable photo is listed as such; it never stops the scan."""
    from PIL import Image, ImageOps

    folder, out = check_folders(folder, out)
    review = Review.open_or_new(out, folder, detector, cutoff)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    todo = [p for p in find_photos(folder) if not review.knows(p)]
    review.data["not_checked"] = [review.name(p) for p in find_others(folder)]
    review.save()
    for count, path in enumerate(todo, 1):
        entry = {"size_bytes": path.stat().st_size, "width": None, "height": None, "time": None, "latitude": None,
                 "longitude": None, "error": None}  # fmt: skip
        flags, thumb = [], None
        try:
            with Image.open(path) as opened:
                exif = opened.getexif()
                entry["time"], where = taken_at(exif), position(exif)
                entry["latitude"], entry["longitude"] = where or (None, None)
                image = ImageOps.exif_transpose(opened).convert("RGB")  # upright, as a browser shows it
            entry["width"], entry["height"] = image.size
            thumb = ImageOps.contain(image, (480, 480))
            boxes, scores = detect(image)
            flags = [(b, s, *crop_around(image, b)) for b, s in zip(boxes, scores) if s >= cutoff]
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:  # broken or cut-off files
            entry["error"] = str(error)[:200] or type(error).__name__
        review.add_photo(path, entry, flags, thumb)
        review.save()
        log(f"{count}/{len(todo)} {path.name}: " + (f"COULD NOT BE READ ({entry['error']})" if entry["error"] else f"{len(flags)} to check"))
    if review.data["not_checked"]:
        log(f"NOT CHECKED: {len(review.data['not_checked'])} videos, raw or HEIC files")
    return review
