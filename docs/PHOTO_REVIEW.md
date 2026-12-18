# Photo review: a demo for search and rescue teams

A team flies its own drone, its own way. Afterwards this program looks through the
photos on a laptop and shows the spots that may be a person, most likely first. A
person decides about each one. It never controls a drone and needs no internet once
installed.

**This is a prototype to collect advice on, not a tool to search with.** On photos from
two drones it was not chosen with, it marked 80 % of the people, so about 1 in 5 were missed. "Nothing flagged" never means "nobody is there", so every
photo still has to be looked through by a person.

![The photo review checking a flag: a close-up of a person lying in a field, and the whole photo](images/photo_review.jpg)

*Checking a flag. Left, a close-up of the spot; right, where it is in the whole photo. Photo: HERIDAL
test set, Pasi Pyrrö, CC BY 3.0.*

## Start it

Needs this repository's Python environment with the detector (see the
[README](../README.md)).

```bash
python -m sardrone.photoreview scan ~/Photos/flight1 --out ~/Reviews/flight1
```

```bash
python -m sardrone.photoreview open ~/Reviews/flight1
```

The page opens at http://127.0.0.1:8793. Only that computer can reach it. The photos are
only read; crops, decisions and a log of changes go to the review folder, which only your
user account can open. Nothing is sent anywhere; the detector library's usage statistics are
switched off.

- **More photos:** stop the page (Ctrl-C) and run the same scan again. It adds new photos,
  retries those that could not be read, and keeps every decision.
- **Several memory cards:** give each its own sub-folder, because drones reuse file names. A
  different photo under a known name is refused.
- **Photos moved to another disk:** add `--photos FOLDER` to `open`.
- **On another computer:** it also needs the published `yolo26m.pt` (44 MB, from
  github.com/ultralytics/assets, release v8.4.0) in `runs/pretrained/`. The first scan
  without it stops and prints the two commands to fetch it and how to check its SHA-256;
  nothing is downloaded by itself. So far it has only been run on a Mac. The code avoids what we know fails on Windows, but
  nobody has tried it there.

JPEG, PNG and TIFF photos are checked. Videos, raw and HEIC files are not, and the program
lists them. Thermal images were never tested.

## The page

1. **Check flags**: a close-up and the whole photo. `P` person, `N` not a person, `U` unsure,
   `Z` undo, `O` full photo. When one photo has more than three flags, often the same stones,
   you can check its close-ups side by side.
2. **Look through photos**: every photo, with or without flags. Zoom in, mark a person the
   detector missed, tick the photo off.
3. **Results**: people and unsure spots with the photo's time and position, also as MGRS / USNG.
   Saved as GeoJSON for map programs, or as a table (CSV) with every flag. "Also show not a
   person" brings back a flag that was rejected by mistake.

The position is where the **camera** was, not the person. With a tilted camera or a high
flight the person can be far from it. If the drone wrote them down (DJI does), the page also
gives the camera's direction, tilt and height above take-off. Photos without a GPS position are left out of the map
file, and the page says how many.

## What we measured

The detector is the published YOLO26m, not trained by us, shown each photo enlarged 1.25 times
(tiles of 1024 px shown at 1280, plus the whole photo), cut-off 0.0463.

**How it was chosen.** First on HERIDAL, real drone photos (4000 x 3000) of people in wild
terrain, where v21, YOLO26m trained by us on 666 of these photos, won by one person and passed
its test. Then we ran both, unchanged, on two sets from other drones that neither had seen:

| People marked, cut-off from HERIDAL | WiSARD, USA, 264 photos, 1,022 people | SARD, Croatia, 1,983 frames, 6,532 people |
|---|---|---|
| **YOLO26m as published** | **80 %** (76 to 83 %), 77 % of flags right | **80 %** (78 to 81 %), 83 % of flags right |
| v21, trained by us on HERIDAL | 73 % (69 to 76 %), 77 % right | 62 % (60 to 63 %), 79 % right |
| v0, the first demo detector | 48 %, 82 % right | 55 %, 90 % right |

Training on HERIDAL helped a little there and cost on other drones, so the page uses YOLO26m.
Because we chose it after seeing these two sets, its 80 % is slightly flattering; it was never
run on the HERIDAL test photos. Frames of one flight or one video are alike, so the intervals
are too narrow. Rules and code: [cameras.py](../sardrone/photoreview/cameras.py).

### On HERIDAL

The rules were written before the numbers ([larger.py](../sardrone/photoreview/larger.py)).
HERIDAL's own lists share flights between training and test, so we left out 658 photos to keep them apart;
on 222 validation photos, take the detector that marks the most people at 3 flags per photo,
then use its cut-off unchanged, once, on the 101 test photos.

| Validation, 189 people, 3 flags per photo | People marked |
|---|---|
| **v21**, YOLO26m trained by us | **181 (96 %)** |
| YOLO26m as published, not trained by us | 180 (95 %) |
| v20 and v19, YOLO11n trained by us | 128 and 114 |
| v0, YOLO11n as published (the earlier demo detector) | 75 (40 %) |

| Test, v21 at cut-off 0.1613 | |
|---|---|
| People marked | 274 of 337: 81 % (95 % interval 76 to 86 %) |
| Flags to check | 476 in 101 photos, 202 of them wrong |
| Photos without any flag | 6, with 10 people in them |
| With v0's number of flags (215) | 187 people marked instead of v0's 126 |
| Time | 3.5 to 5 s per 4K photo on an Apple laptop's GPU, the same for YOLO26m |

Our aim was 68 % of people marked with at least 59 % of flags right, roughly an average human
reviewer in the AIR paper (arXiv 2111.09406) by a stricter rule. v21 marks 81 % with 60 % right
at a slightly higher cut-off (0.184). Some places stay hard: 5 of 22 people marked at BRA, 6 of
20 at BRS.

### The earlier detector, v0

On HERIDAL's own 155 validation photos:

| Validation, 275 people | 1 flag per photo | 3 flags | 10 flags |
|---|---|---|---|
| **v0**, pretrained YOLO11n, not trained by us | 34.5 % | **52.0 %** | 67.3 % |
| v4 | 29.1 % | 42.5 % | 63.6 % |
| v6 | 22.9 % | 42.5 % | 66.5 % |
| v13, our best on the SARD photos | 20.7 % | 38.2 % | 52.4 % |

| Test, v0 at cut-off 0.1241 | |
|---|---|
| People marked | 126 of 337: 37 % (95 % interval 28 to 46 %) |
| Flags to check | 215 in 101 photos, 89 of them wrong |
| Photos with at least one person marked | 52 of 101 (all 101 have people) |
| Photos without any flag | 34, with 99 people in them |
| Time | 0.55 s per photo on an Apple laptop's GPU |

- On HERIDAL the training added one person in 189; the gain is the larger detector and the enlarged view.
- A flag counts when it lies on or close to the person. That is looser than the scorecard's
  rule, so these numbers cannot be compared with the README's.
- Every test photo has people in it. Real searches are mostly empty photos, so the share of
  wrong flags will be higher there. We have not measured that.
- One person reviews at a time. There are no accounts, so the log says when a flag was decided,
  not by whom.
- We did not measure whether a person with this page finds more, or is faster, than a person
  without it. That is the question that matters, and it needs a real team.

## A five-minute demo

1. Say what it is: a prototype, it misses about 1 in 5 people, and you want to know what would help.
2. Show the scan of a small folder, then the page. Decide five flags with the keys.
3. Open "Look through photos". Open a photo without flags and find someone the detector
   missed. Mark them. This shows the limit better than any number.
4. Open "Results" and save the map file.
5. Ask: How do you look through photos today? How many per flight? Which map program? What
   would make you trust or drop this? Could you share photos from a training exercise?

Bring HERIDAL test photos (`awk 'NR%4==1'` of `ImageSets/Main/test.txt` makes 26), not photos
the detector was trained on, and not photos of a real incident. If a team tries its own photos, they
stay on the laptop.

## What teams can already use

[ADIAT](https://github.com/crgrove/automated-drone-image-analysis-tool) is free, open source,
works offline and looks for unusual colours or heat. Loc8, Eagle Eyes Search and SARUAV are
other programs for the same job; SARUAV also recognises people. So this idea is not new, and
we have not compared ours with any of them. Ask a team which they use.

## Credits and licences

HERIDAL photos: copy by Pasi Pyrrö, [Zenodo 5662351](https://zenodo.org/records/5662351),
CC BY 3.0; name it when showing them. The detector is Ultralytics YOLO26, AGPL-3.0. WiSARD (University of Washington) and SARD
(Sambolek and Ivasic-Kos) were used for testing only; see the README for their sources. Check both
before any commercial use.
