"""Look through a folder of drone photos and list what might be a person.

The photos are only read. Everything goes into the review folder: `review.json` and small crops.
Scanning again adds new photos (the next memory card) and keeps every decision already made.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from sardrone.photoreview.photo import camera_angles, find_others, find_photos, position, taken_at
from sardrone.photoreview.review import Review, fingerprint

ROOT = Path(__file__).resolve().parents[2]
VERSION, CUTOFF = "yolo26m", 0.0463  # as published; cut-off from HERIDAL validation, see larger.py and cameras.py
ENLARGED = ("v21", "yolo26s", "yolo26m")  # these look at the photo enlarged 1.25 times, as they were chosen and tested
CROP_PX = 320  # side of the square shown to the reviewer, in photo pixels (larger for a large box)


DEFAULT_URL = f"https://github.com/ultralytics/assets/releases/download/v8.4.0/{VERSION}.pt"
DEFAULT_SHA256 = "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7"  # 44,255,705 bytes


def missing_default() -> str:
    """What to do when the detector the page was tested with is not on this computer. Nothing is downloaded by itself."""
    target = ROOT / "runs" / "pretrained" / f"{VERSION}.pt"
    return (f"the detector is not on this computer yet. Fetch it once (44 MB), then scan again:\n"
            f"    mkdir -p '{target.parent}'\n"
            f"    curl -L -o '{target}' {DEFAULT_URL}\n"
            f"Check it before use: its SHA-256 must be {DEFAULT_SHA256}\n"
            f"    shasum -a 256 '{target}'")  # fmt: skip


def load_model(version_or_weights: str):
    os.environ.setdefault("YOLO_OFFLINE", "true")  # otherwise the library sends usage statistics when it can
    from ultralytics import YOLO

    run = ROOT / "runs" / "train" / version_or_weights / "run.json"
    if run.exists():
        return YOLO(json.loads(run.read_text())["weights"])
    if version_or_weights == "v0":  # the published YOLO11n as it is
        version_or_weights = str(ROOT / ".cache" / "ultralytics" / "yolo11n.pt")
    elif version_or_weights in ENLARGED:  # on another computer: copy the weights file here
        version_or_weights = str(ROOT / "runs" / ("train/v21/weights/best.pt" if version_or_weights == "v21" else f"pretrained/{version_or_weights}.pt"))
    if not Path(version_or_weights).exists():
        if version_or_weights == str(ROOT / "runs" / "pretrained" / f"{VERSION}.pt"):  # the default, on a new computer
            raise FileNotFoundError(missing_default())
        raise FileNotFoundError(f"no trained detector {version_or_weights!r}: neither {run} nor a weights file")
    return YOLO(version_or_weights)


def find_people(model, image, device: str, enlarged: bool = True):
    """(boxes, scores), most confident first, in pixels of the full-size photo. `enlarged`: tiles of
    1024 px shown at 1280 plus the whole photo, the way v21 was chosen and tested; else tiles of 1280."""
    if enlarged:
        from sardrone.photoreview.larger import find_people as enlarged_view

        return enlarged_view(model, image, device)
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
    photos = find_photos(folder)
    if not photos:
        raise ValueError(f"no JPEG, PNG or TIFF photos in {folder}")
    review = Review.open_or_new(out, folder, detector, cutoff)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    todo = review.to_scan(photos)
    review.data["not_checked"] = [review.name(p) for p in find_others(folder)]
    review.save()
    for count, (path, index) in enumerate(todo, 1):
        entry = {"fingerprint": None, "width": None, "height": None, "time": None, "latitude": None, "longitude": None,
                 "height_m": None, "facing_deg": None, "tilt_deg": None, "error": None}  # fmt: skip
        flags, thumb = [], None
        try:
            entry["fingerprint"] = fingerprint(path)
            with Image.open(path) as opened:
                try:
                    exif = opened.getexif()
                    entry["time"], where = taken_at(exif), position(exif)
                    entry["latitude"], entry["longitude"] = where or (None, None)
                    entry |= camera_angles(path)
                except Exception as error:  # damaged notes in a good picture: look at the picture anyway
                    log(f"{path.name}: time or place could not be read ({error})")
                    opened.info.pop("exif", None)
                    opened.info.pop("xmp", None)
                    image = opened.convert("RGB")
                else:
                    image = ImageOps.exif_transpose(opened).convert("RGB")  # upright, as a browser shows it
            entry["width"], entry["height"] = image.size
            thumb = ImageOps.contain(image, (480, 480))
            boxes, scores = detect(image)
            flags = [(b, s, *crop_around(image, b)) for b, s in zip(boxes, scores) if s >= cutoff]
        except Exception as error:  # whatever is wrong with one photo, the others still get checked; a new scan tries it again
            entry["error"] = str(error)[:200] or type(error).__name__
        review.add_photo(path, entry, flags, thumb, index)
        review.save()
        log(f"{count}/{len(todo)} {path.name}: " + (f"COULD NOT BE CHECKED ({entry['error']})" if entry["error"] else f"{len(flags)} to check"))
    failed = sum(p["error"] is not None for p in review.data["photos"])
    if failed:
        log(f"NOT CHECKED: {failed} photos could not be read. Scan again to retry them")
    if review.data["not_checked"]:
        log(f"NOT CHECKED: {len(review.data['not_checked'])} videos, raw or HEIC files")
    return review
