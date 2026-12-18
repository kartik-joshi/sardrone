"""Final test of the difference method (`flights.py`, "shift") in places it was not developed on.

    python -m sardrone.planted.final make
    python -m sardrone.planted.final run
    python -m sardrone.planted.final report

RULES, fixed on 14 December 2026 before any of these places was made into pieces or planted on, and
with results of only two detectors (v0, v19) on the development places known:

New places   the HERIDAL test photos, one unit per place (MED left out, it is also a development place;
             places with fewer than MIN_PEOPLE labelled people left out); the second half of SARD in five
             stretches; the WiSARD colour flight. Not secret: the labels were used before to score
             detectors (photo review, `transplant.py`), but never for planting or for this method.
Method       exactly `flights.estimates`, kind "tight", cut-off 0.1. The planted people and the known
             places are the ten development places. No choice is left open.
Detectors    DETECTORS below. v1 is left out because it finds almost nobody. A detector that had photos of
             SARD in its training is not tested on SARD; known places it was trained on are not used.
MAIN NUMBER  mean over all (detector, place) cases of |error of "home"| - |error of "shift"|, in points.
CLAIM        planting helps, if the 95 % interval (2,000 draws of whole places) is above zero.
ALSO SHOWN   the same with known places from other drones only ("new drone"), where the development
             places say it should NOT help for trained detectors; "scores"; and counting on n labelled people.
Limits       SARD's halves are one shoot, so its five stretches are not independent new flights. "shift"
             knows the median person size in pixels, as a team does from flying height and camera.

RESULT, 14 December 2026 (151 cases, 16 places, 11 detectors): the claim is supported, the gain is small.
    home minus shift +3.8 points (+0.6 to +6.4); mean absolute error home 18.0, scores 17.5, shift 14.2.
    From other drones only: +6.0 (+2.9 to +9.6); home 22.3, shift 16.3.
    Labelling and counting 5 people of the new place is 14 points off, 10 people about 10.
Looked at afterwards, not planned (`final_check.py`): person size alone does not explain it (20.1 off); the
simple share of planted people found does as well (13.6); all of the gain is in the HERIDAL places and WiSARD,
none on SARD (home 11.2, shift 12.8).
"""

from __future__ import annotations

import argparse

import numpy as np

from sardrone.planted import flights, pilot

OUT = pilot.HERE / "runs" / "planted" / "final"
DETECTORS = ("v0", "v4", "v6", "v8", "v9", "v13", "v19", "v20", "v21", "yolo26s", "yolo26m")
MIN_PEOPLE, SEED, CUT, COUNTS = 15, 1305, 0.1, (5, 10, 20, 40)


def drone(unit: str) -> str:
    return "sard" if unit.startswith("SARD") else "wisard" if unit == "WISARD" else "heridal"


def units() -> dict[str, dict]:
    out: dict[str, dict] = {}
    names = sorted((pilot.HERIDAL / "JPEGImages").glob("test_*"))
    for path, boxes in pilot.heridal_people([p.stem for p in names]).items():
        place = path.stem.split("_")[1]
        if place != "MED":
            out.setdefault(place, {})[path] = boxes
    out = {u: photos for u, photos in out.items() if sum(map(len, photos.values())) >= MIN_PEOPLE}
    sard = list(pilot.sard_half(False).items())
    edges = np.linspace(0, len(sard), flights.SARD_BLOCKS + 1).astype(int)
    for k in range(flights.SARD_BLOCKS):
        out[f"SARD{k + 6}"] = dict(sard[edges[k] : edges[k + 1]])
    folder = pilot.home() / "data/real/wisard/sample/210417_MtErie_Enterprise_VIS_0003"
    flight = {}
    for path in sorted(folder.glob("*.jpeg")):
        label, boxes = path.with_suffix(".txt"), []
        for line in label.read_text().splitlines() if label.exists() else []:
            if line.strip():
                _, x, y, w, h = (float(v) for v in line.split())
                boxes.append(((x - w / 2) * 3840, (y - h / 2) * 2160, (x + w / 2) * 3840, (y + h / 2) * 2160))
        flight[path] = boxes
    out["WISARD"] = flight
    return out


def both(detector: str) -> flights.Scores:
    """Development and new places in one table, so `flights.estimates` is used unchanged."""
    known, new = flights.Scores(flights.OUT, detector), flights.Scores(OUT, detector)
    known.by.update(new.by)
    known.new = new.units
    return known


def cases(detector: str, other_drone: bool) -> list[dict]:
    s, out = both(detector), []
    for unit in s.new:
        if drone(unit) in pilot.SEEN.get(detector, ()) and drone(unit) == "sard":
            continue
        homes = [h for h in s.units if (detector, h) not in flights.TRAINED_ON and not (other_drone and drone(h) == drone(unit))]
        if len(homes) < 2:
            continue
        truth = s.real(unit, CUT).mean()
        guess = flights.estimates(s, unit, homes, CUT, "tight")
        row = {"detector": detector, "unit": unit, "truth": 100 * truth} | {k: 100 * (v - truth) for k, v in guess.items()}
        out.append(row | {n: flights.count_errors(s, unit, CUT, n) for n in COUNTS})
    return out


def gain(rows: list[dict], draws: int = 2000) -> tuple[float, float, float]:
    """Mean of |home| - |shift| and its interval, drawing whole places."""
    by: dict[str, list] = {}
    for r in rows:
        by.setdefault(r["unit"], []).append(abs(r["home"]) - abs(r["shift"]))
    names, rng = list(by), np.random.default_rng(SEED)
    drawn = [np.mean([v for i in rng.integers(len(names), size=len(names)) for v in by[names[i]]]) for _ in range(draws)]
    return float(np.mean([v for vs in by.values() for v in vs])), *(float(v) for v in np.percentile(drawn, (2.5, 97.5)))


def report() -> None:
    for title, other in (("MAIN: all known places", False), ("new drone: known places from other drones only", True)):
        rows = [r for d in DETECTORS if (OUT / f"scores_{d}.json").exists() for r in cases(d, other)]
        print(f"\n{title}: {len(rows)} cases, {len({r['unit'] for r in rows})} places, {len({r['detector'] for r in rows})} detectors")
        for r in rows:
            print(f"  {r['detector']:8s} {r['unit']:6s} found {r['truth']:4.0f} %   error  " + "  ".join(f"{k} {r[k]:+4.0f}" for k in ("home", "scores", "planted", "shift")))
        print("  mean absolute error  " + "  ".join(f"{k} {np.mean([abs(r[k]) for r in rows]):.1f}" for k in ("home", "scores", "planted", "shift")))
        print("  counting on labelled people  " + "  ".join(f"{n}: {np.nanmean([r[n] for r in rows]):.1f}" for n in COUNTS))
        print("  home minus shift: {:+.1f} points ({:+.1f} to {:+.1f})".format(*gain(rows)), flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("make", "run", "report"))
    parser.add_argument("--device", default="mps")
    args = parser.parse_args(argv)
    if args.command == "make":
        flights.make(units(), OUT, donor_units=flights.units(), kinds=("tight",))
    elif args.command == "run":
        missing = [d for d in DETECTORS if not (flights.OUT / f"scores_{d}.json").exists()]
        flights.run(missing, args.device, flights.OUT)
        flights.run(DETECTORS, args.device, OUT)
    else:
        report()


if __name__ == "__main__":
    main()
