"""Cut a person out of one drone photo and place them in another.

The cut follows the person's outline (GrabCut, started from the labelled box; nothing here uses a
person detector, which would favour people that detectors find easily). The edge is softened over
about a pixel, the person is scaled, and the brightness follows the ground at the new place.
"""

from __future__ import annotations

import cv2
import numpy as np

MARGIN = 0.6  # ground kept around the box on each side, as a share of the box
MIN_FILL, MAX_FILL = 0.12, 0.92  # share of the box the outline may cover; outside this GrabCut failed


def cut_out(image: np.ndarray, box, margin: float = MARGIN) -> dict | None:
    """`image`: H x W x 3, uint8. Returns the crop, its soft mask (0 to 1) and the box inside the crop."""
    height, width = image.shape[:2]
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w < 6 or h < 6:
        return None
    cx0, cy0 = int(max(x0 - margin * w, 0)), int(max(y0 - margin * h, 0))
    cx1, cy1 = int(min(x1 + margin * w, width)), int(min(y1 + margin * h, height))
    crop = image[cy0:cy1, cx0:cx1].copy()
    rect = (int(round(x0 - cx0)), int(round(y0 - cy0)), int(round(w)), int(round(h)))
    if rect[0] < 1 or rect[1] < 1 or rect[0] + rect[2] >= crop.shape[1] or rect[1] + rect[3] >= crop.shape[0]:
        return None  # cut by the photo's edge: there is no ground around the person to compare with
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.setRNGSeed(0)
    try:
        cv2.grabCut(crop, mask, rect, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    solid = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    count, parts, stats, _ = cv2.connectedComponentsWithStats(solid)
    if count < 2:
        return None
    largest = stats[1:, cv2.CC_STAT_AREA].max()
    solid = np.isin(parts, [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 0.1 * largest]).astype(np.uint8)
    if not MIN_FILL <= solid.sum() / (rect[2] * rect[3]) <= MAX_FILL:
        return None
    soft = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), 0.8)
    return {"crop": crop, "mask": soft, "box": (rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3])}


def with_halo(piece: dict) -> dict:
    """The person with a fading rim of their own ground: keeps the shadow and body parts GrabCut lost."""
    x0, y0, x1, y1 = piece["box"]
    spread = 0.12 * max(x1 - x0, y1 - y0)
    size = 2 * int(np.ceil(spread)) + 1
    wide = cv2.dilate((piece["mask"] > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    return piece | {"mask": np.maximum(piece["mask"], cv2.GaussianBlur(wide.astype(np.float32), (0, 0), max(spread / 2, 0.8)))}


def resized(piece: dict, scale: float) -> dict:
    crop, mask = piece["crop"], piece["mask"]
    size = (max(int(round(crop.shape[1] * scale)), 4), max(int(round(crop.shape[0] * scale)), 4))
    how = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    fx, fy = size[0] / crop.shape[1], size[1] / crop.shape[0]
    x0, y0, x1, y1 = piece["box"]
    return {"crop": cv2.resize(crop, size, interpolation=how), "mask": np.clip(cv2.resize(mask, size, interpolation=how), 0, 1),
            "box": (x0 * fx, y0 * fy, x1 * fx, y1 * fy)}  # fmt: skip


def brightness_gain(donor_ground: np.ndarray, target_ground: np.ndarray) -> float:
    return float(np.clip((target_ground.mean() + 1) / (donor_ground.mean() + 1), 0.6, 1.6))


def plant(tile: np.ndarray, piece: dict, centre, scale: float = 1.0, flip: bool = False) -> tuple[np.ndarray, tuple]:
    """A copy of `tile` with the person at `centre` (x, y), and the person's box in the tile."""
    piece = resized(piece, scale)
    crop, mask, (bx0, by0, bx1, by1) = piece["crop"], piece["mask"], piece["box"]
    h, w = mask.shape
    if flip:
        crop, mask, bx0, bx1 = crop[:, ::-1], mask[:, ::-1], w - bx1, w - bx0
    x = int(round(min(max(centre[0] - w / 2, 0), tile.shape[1] - w)))
    y = int(round(min(max(centre[1] - h / 2, 0), tile.shape[0] - h)))
    out = tile.copy()
    under = out[y : y + h, x : x + w].astype(np.float32)
    ground = mask < 0.05
    gain = brightness_gain(crop[ground], under[ground]) if ground.any() else 1.0
    alpha = mask[..., None]
    out[y : y + h, x : x + w] = np.clip(alpha * crop.astype(np.float32) * gain + (1 - alpha) * under, 0, 255).astype(np.uint8)
    return out, (x + bx0, y + by0, x + bx1, y + by1)
