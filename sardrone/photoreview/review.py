"""One review: photos, flags and what people decided. Saved as `review.json` after every change."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sardrone import coords, filelock

VERSION = 2
STATUSES = ("unreviewed", "confirmed", "rejected", "unsure")
COMPASS = ("north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fingerprint(path: Path) -> str:
    """Tells two photos with the same name apart. Both ends of the file are enough: the start holds time and place."""
    size, part = Path(path).stat().st_size, 65536
    with open(path, "rb") as f:
        start = f.read(part)
        f.seek(max(0, size - part))
        return hashlib.sha256(str(size).encode() + start + f.read(part)).hexdigest()[:16]


def camera_text(p: dict) -> str:
    """Where the camera looked, if the drone wrote it down: which way to go from the point."""
    if p["tilt_deg"] is None:
        return "Camera direction unknown."
    height = "" if p["height_m"] is None else f", {p['height_m']:.0f} m above take-off"
    if p["tilt_deg"] <= -80:
        return f"Camera looked straight down{height}."
    if p["tilt_deg"] > -5:
        return f"Camera looked level or upwards{height}: the person can be far away."
    facing = "an unknown direction" if p["facing_deg"] is None else COMPASS[round(p["facing_deg"] / 45) % 8]
    return f"Camera looked towards {facing}, {-p['tilt_deg']:.0f} degrees below level{height}."


def grid_reference(p: dict) -> str | None:
    """MGRS / USNG, which many teams use on the radio."""
    return None if p["latitude"] is None or abs(p["latitude"]) > 80 else coords.to_mgrs(p["latitude"], p["longitude"])


class Review:
    def __init__(self, out: Path, data: dict):
        self.out, self.data, self.lock = Path(out), data, threading.RLock()

    # ---- file ----

    @classmethod
    def load(cls, out: Path) -> Review:
        try:
            data = json.loads((Path(out) / "review.json").read_text(encoding="utf-8"))
            version, _ = data["version"], (data["photos"], data["flags"], data["folder"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"the review file in {out} is damaged") from None
        if version != VERSION:
            raise ValueError(f"the review in {out} was made by another version of this program: scan into a new folder")
        return cls(out, data)

    @classmethod
    def open_or_new(cls, out: Path, folder: Path, detector: str, cutoff: float) -> Review:
        out = Path(out)
        if (out / "review.json").exists():
            review = cls.load(out)
            for key, value in (("folder", str(folder)), ("detector", detector), ("cutoff", cutoff)):
                if review.data[key] != value:
                    raise ValueError(f"this review was made with {key} {review.data[key]!r}, not {value!r}: use a new review folder")
            return review
        out.mkdir(parents=True, exist_ok=True, mode=0o700)
        return cls(out, {"version": VERSION, "id": uuid.uuid4().hex, "folder": str(folder), "detector": detector, "cutoff": cutoff,
                         "created": now(), "photos": [], "flags": [], "not_checked": [], "log": []})  # fmt: skip

    def save(self) -> None:
        """Written to a second file first: a crash or a full disk never leaves half a review."""
        with self.lock:
            part = self.out / "review.json.part"
            with open(part, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=1)
                f.flush()
                os.fsync(f.fileno())
            os.replace(part, self.out / "review.json")

    @staticmethod
    def hold(out: Path):
        """Keep this while scanning or reviewing: two programs saving one review would undo each other's work."""
        Path(out).mkdir(parents=True, exist_ok=True, mode=0o700)  # people and places: for this user only
        return filelock.hold(Path(out) / "in-use.lock", "this review is already open: stop the other program first (Ctrl-C in its window)")

    # ---- scanning ----

    def name(self, path: Path) -> str:
        return Path(path).resolve().relative_to(self.data["folder"]).as_posix()

    def to_scan(self, paths) -> list[tuple[Path, int | None]]:
        """(photo, None) for new ones; (photo, its number) for those that could not be checked last time."""
        known, out = {p["photo"]: i for i, p in enumerate(self.data["photos"])}, []
        for path in paths:
            index = known.get(self.name(path))
            if index is None or self.data["photos"][index]["error"]:
                out.append((path, index))
            elif self.data["photos"][index]["fingerprint"] != fingerprint(path):  # drones reuse names such as DJI_0001.JPG
                raise ValueError(f"{self.name(path)} is not the photo scanned before: put each memory card in its own sub-folder")
        return out

    def add_photo(self, path: Path, entry: dict, flags, thumb=None, index: int | None = None) -> None:
        if index is None:
            index = len(self.data["photos"])
        if thumb is not None:
            (self.out / "thumbs").mkdir(exist_ok=True)
            thumb.save(self.out / "thumbs" / f"{index}.jpg", quality=80)
        first = len(self.data["flags"])
        for k, (_, _, crop, _) in enumerate(flags):
            crop.save(self.out / "crops" / f"{first + k}.jpg", quality=90)
        self.data["photos"][index : index + 1] = [{"photo": self.name(path), **entry, "looked_through": False}]
        for box, score, _, where in flags:
            self._new_flag(index, box, round(float(score), 4), "detector", where)

    def _new_flag(self, photo: int, box, confidence, source: str, where) -> dict:
        flag = {"id": len(self.data["flags"]), "photo": photo, "box": [round(float(v), 1) for v in box], "crop": list(where),
                "confidence": confidence, "source": source, "status": "unreviewed", "decided": None}  # fmt: skip
        self.data["flags"].append(flag)
        return flag

    # ---- deciding ----

    def decide(self, flag_id: int, status: str, seen_as: str | None = None) -> None:
        """`seen_as`: the status on the reviewer's screen. If it changed since, in another tab, nothing is overwritten."""
        if status not in STATUSES:
            raise ValueError(f"unknown status {status!r}")
        with self.lock:
            flag = self._get("flags", flag_id)
            if seen_as is not None and seen_as != flag["status"]:
                raise ValueError("this flag was decided in another window. Reload this page")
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
            entry = self._get("photos", photo)
            before, entry["looked_through"] = entry["looked_through"], bool(done)
            try:
                self.save()
            except OSError:
                entry["looked_through"] = before
                raise

    def _get(self, kind: str, index: int) -> dict:
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(self.data[kind]):
            raise ValueError(f"no such entry in {kind}: {index!r}")
        return self.data[kind][index]

    def path(self, photo: int) -> Path:
        return Path(self.data["folder"]) / self._get("photos", photo)["photo"]

    def use_folder(self, folder: Path) -> None:
        """The photos were moved. Another flight with the same file names must not slip in."""
        self.data["folder"] = str(Path(folder).resolve())
        for i, p in enumerate(self.data["photos"]):
            if not p["error"] and self.path(i).exists() and fingerprint(self.path(i)) != p["fingerprint"]:
                raise ValueError(f"{p['photo']} in {folder} is not the photo that was scanned")

    def for_page(self) -> dict:
        with self.lock:
            photos = [{**p, "camera": camera_text(p), "mgrs": grid_reference(p)} for p in self.data["photos"]]
            return {**{k: v for k, v in self.data.items() if k != "log"}, "photos": photos}

    # ---- results ----

    def geojson(self, statuses=("confirmed", "unsure")) -> dict:
        """Flags with a position. The place is where the CAMERA was, not the person, and every point says so.

        `review` lets the search map replace this review's earlier flags, so one that was taken back goes away."""
        titles, features = {"confirmed": "Person in photo", "unsure": "Possible person in photo"}, []
        with self.lock:
            for f in self.data["flags"]:
                p = self.data["photos"][f["photo"]]
                if f["status"] not in statuses or p["latitude"] is None:
                    continue
                features.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [p["longitude"], p["latitude"]]},
                                 "properties": {"title": f"{titles.get(f['status'], f['status'])} (CAMERA position)",
                                                "description": f"The camera was here, not the person. {camera_text(p)} "
                                                               f"Photo {p['photo']}, {p['time'] or 'time unknown'}.",
                                                "photo": p["photo"], "confidence": f["confidence"], "status": f["status"],
                                                "time": p["time"], "position_kind": "camera", "source": f["source"],
                                                "camera": camera_text(p), "flag": f["id"]}})  # fmt: skip
            return {"type": "FeatureCollection", "review": self.data["id"], "features": features}

    def csv(self) -> str:
        """Every flag, also those without a position."""
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["flag", "photo", "status", "flagged_by", "confidence", "photo_time", "camera_latitude", "camera_longitude", "camera_mgrs",
                    "camera_height_above_takeoff_m", "camera_facing_deg", "camera_tilt_deg", "x0", "y0", "x1", "y1", "decided_utc"])  # fmt: skip
        with self.lock:
            for f in self.data["flags"]:
                p = self.data["photos"][f["photo"]]
                name = "'" + p["photo"] if p["photo"][:1] in "=+-@" else p["photo"]  # a spreadsheet must not run a file name
                w.writerow([f["id"], name, f["status"], f["source"], f["confidence"], p["time"], p["latitude"], p["longitude"],
                            grid_reference(p), p["height_m"], p["facing_deg"], p["tilt_deg"], *f["box"], f["decided"]])  # fmt: skip
        return "﻿" + out.getvalue()  # the mark that makes Excel read accents correctly
