"""One review: photos, flags and what people decided. Saved as `review.json` after every change."""

from __future__ import annotations

import csv
import fcntl
import io
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

STATUSES = ("unreviewed", "confirmed", "rejected", "unsure")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Review:
    def __init__(self, out: Path, data: dict):
        self.out, self.data, self.lock = Path(out), data, threading.RLock()

    # ---- file ----

    @classmethod
    def load(cls, out: Path) -> Review:
        return cls(out, json.loads((Path(out) / "review.json").read_text()))

    @classmethod
    def open_or_new(cls, out: Path, folder: Path, detector: str, cutoff: float) -> Review:
        out = Path(out)
        if (out / "review.json").exists():
            review = cls.load(out)
            for key, value in (("folder", str(folder)), ("detector", detector), ("cutoff", cutoff)):
                if review.data[key] != value:
                    raise ValueError(f"this review was made with {key} {review.data[key]!r}, not {value!r}: use a new review folder")
            return review
        out.mkdir(parents=True, exist_ok=True)
        return cls(out, {"version": 1, "folder": str(folder), "detector": detector, "cutoff": cutoff, "created": now(),
                         "photos": [], "flags": [], "not_checked": [], "log": []})  # fmt: skip

    def save(self) -> None:
        """Written to a second file first: a crash or a full disk never leaves half a review."""
        with self.lock:
            part = self.out / "review.json.part"
            with open(part, "w") as f:
                json.dump(self.data, f, indent=1)
                f.flush()
                os.fsync(f.fileno())
            os.replace(part, self.out / "review.json")

    @staticmethod
    def hold(out: Path):
        """Keep this while scanning or reviewing: two programs saving one review would undo each other's work."""
        Path(out).mkdir(parents=True, exist_ok=True)
        handle = open(Path(out) / "in-use.lock", "w")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            raise ValueError("this review is open in another window: close it first") from None
        return handle

    # ---- scanning ----

    def name(self, path: Path) -> str:
        return Path(path).resolve().relative_to(self.data["folder"]).as_posix()

    def knows(self, path: Path) -> bool:
        """Scanned before, and still the same file. Drones reuse names such as DJI_0001.JPG."""
        name, size = self.name(path), Path(path).stat().st_size
        for p in self.data["photos"]:
            if p["photo"] == name:
                if p["size_bytes"] != size:
                    raise ValueError(f"{name} changed since it was scanned: put each memory card in its own sub-folder")
                return True
        return False

    def add_photo(self, path: Path, entry: dict, flags, thumb=None) -> None:
        index = len(self.data["photos"])
        if thumb is not None:
            (self.out / "thumbs").mkdir(exist_ok=True)
            thumb.save(self.out / "thumbs" / f"{index}.jpg", quality=80)
        self.data["photos"].append({"photo": self.name(path), **entry, "looked_through": False})
        for box, score, crop, where in flags:
            flag = self._new_flag(index, box, round(float(score), 4), "detector", where)
            crop.save(self.out / "crops" / f"{flag['id']}.jpg", quality=90)

    def _new_flag(self, photo: int, box, confidence, source: str, where) -> dict:
        flag = {"id": len(self.data["flags"]), "photo": photo, "box": [round(float(v), 1) for v in box], "crop": list(where),
                "confidence": confidence, "source": source, "status": "unreviewed", "decided": None}  # fmt: skip
        self.data["flags"].append(flag)
        return flag

    # ---- deciding ----

    def decide(self, flag_id: int, status: str) -> None:
        if status not in STATUSES:
            raise ValueError(f"unknown status {status!r}")
        with self.lock:
            flag = self._get("flags", flag_id)
            before = dict(flag)
            self.data["log"].append({"time": now(), "flag": flag_id, "from": flag["status"], "to": status})
            flag["status"], flag["decided"] = status, None if status == "unreviewed" else now()
            try:
                self.save()
            except OSError:  # the page says "not saved", so it must not be saved later by accident either
                flag.update(before)
                self.data["log"].pop()
                raise

    def mark(self, photo: int, x: float, y: float) -> dict:
        """A person the detector missed, marked by hand on the full photo."""
        from PIL import Image, ImageOps

        from sardrone.photoreview.scan import crop_around

        with self.lock:
            entry = self._get("photos", photo)
            if entry["error"] or not (0 <= x < entry["width"] and 0 <= y < entry["height"]):
                raise ValueError("outside the photo")
            box = (x - 30, y - 30, x + 30, y + 30)
            with Image.open(self.path(photo)) as opened:
                crop, where = crop_around(ImageOps.exif_transpose(opened).convert("RGB"), box)
            crop.save(self.out / "crops" / f"{len(self.data['flags'])}.jpg", quality=90)
            flag = self._new_flag(photo, box, None, "person", where)
            try:
                self.decide(flag["id"], "confirmed")
            except OSError:
                self.data["flags"].pop()
                raise
            return flag

    def looked_through(self, photo: int, done: bool) -> None:
        with self.lock:
            self._get("photos", photo)["looked_through"] = bool(done)
            self.save()

    def _get(self, kind: str, index: int) -> dict:
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(self.data[kind]):
            raise ValueError(f"no such entry in {kind}: {index!r}")
        return self.data[kind][index]

    def path(self, photo: int) -> Path:
        return Path(self.data["folder"]) / self._get("photos", photo)["photo"]

    # ---- results ----

    def geojson(self, statuses=("confirmed",)) -> dict:
        """Flags with a position. The place is where the CAMERA was, not the person."""
        features = []
        for f in self.data["flags"]:
            p = self.data["photos"][f["photo"]]
            if f["status"] in statuses and p["latitude"] is not None:
                features.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [p["longitude"], p["latitude"]]},
                                 "properties": {"photo": p["photo"], "confidence": f["confidence"], "status": f["status"],
                                                "time": p["time"], "position_kind": "camera", "source": f["source"],
                                                "flag": f["id"]}})  # fmt: skip
        return {"type": "FeatureCollection", "features": features}

    def csv(self) -> str:
        """Every flag, also those without a position."""
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["flag", "photo", "status", "flagged_by", "confidence", "photo_time", "camera_latitude", "camera_longitude",
                    "x0", "y0", "x1", "y1", "decided_utc"])  # fmt: skip
        for f in self.data["flags"]:
            p = self.data["photos"][f["photo"]]
            name = "'" + p["photo"] if p["photo"][:1] in "=+-@" else p["photo"]  # a spreadsheet must not run a file name
            w.writerow([f["id"], name, f["status"], f["source"], f["confidence"], p["time"], p["latitude"], p["longitude"], *f["box"], f["decided"]])
        return out.getvalue()
