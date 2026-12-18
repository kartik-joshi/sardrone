"""Drone photo review.

    python -m sardrone.photoreview scan ~/Photos/flight1 --out ~/Reviews/flight1
    python -m sardrone.photoreview open ~/Reviews/flight1
"""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sardrone.photoreview", description="Drone photo review")
    commands = parser.add_subparsers(dest="command", required=True)
    s = commands.add_parser("scan", help="look through a folder of photos (run again to add new ones)")
    s.add_argument("folder", type=Path)
    s.add_argument("--out", type=Path, required=True, help="the review folder, outside the photo folder")
    s.add_argument("--detector", help="a trained version or a weights file")
    s.add_argument("--cutoff", type=float, help="lower = more to check, fewer people missed")
    s.add_argument("--device", help="mps, cpu or a GPU number")
    o = commands.add_parser("open", help="review the results in the browser")
    o.add_argument("out", type=Path)
    o.add_argument("--port", type=int, default=8793)
    o.add_argument("--photos", type=Path, help="where the photos are now, if the folder has moved since the scan")
    o.add_argument("--no-browser", action="store_true", help="do not open the page")
    args = parser.parse_args(argv)
    from sardrone.photoreview.review import Review

    try:
        if args.command == "scan":
            from sardrone.photoreview.scan import CUTOFF, ENLARGED, VERSION, best_device, check_folders, find_people, load_model, scan

            if args.detector and args.cutoff is None:
                parser.error("--detector needs its own --cutoff: scores of two detectors cannot be compared")
            detector = args.detector or VERSION
            check_folders(args.folder, args.out)
            model, device = load_model(detector), args.device or best_device()  # first, so a missing detector leaves no folder
            held = Review.hold(args.out)  # noqa: F841 - released when the program ends
            enlarged = detector in ENLARGED or Path(detector).name.startswith("yolo26")
            review = scan(args.folder, args.out, lambda image: find_people(model, image, device, enlarged),
                          cutoff=CUTOFF if args.cutoff is None else args.cutoff, detector=detector)  # fmt: skip
            print(f"{len(review.data['photos'])} photos, {len(review.data['flags'])} flags. Next: python -m sardrone.photoreview open '{args.out}'")
            return 0
        from sardrone.photoreview.server import make_server

        if not (args.out / "review.json").exists():
            raise ValueError(f"no review in {args.out}: scan a folder first")
        held = Review.hold(args.out)  # noqa: F841 - released when the program ends
        review = Review.load(args.out)
        if args.photos:
            review.use_folder(args.photos)
        if review.data["photos"] and not any(review.path(i).exists() for i in range(len(review.data["photos"]))):
            raise ValueError(f"the photos are no longer in {review.data['folder']}: connect the disk, or add --photos FOLDER")
        try:
            server = make_server(review, args.port)
        except OSError:
            raise ValueError(f"port {args.port} is taken: add --port {args.port + 1}") from None
    except KeyboardInterrupt:
        print("\nStopped. What was scanned is saved; the same command goes on from there.")
        return 130
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"Photo review: http://127.0.0.1:{args.port} (Ctrl-C stops it; decisions are saved as you go)", flush=True)
    if not args.no_browser:
        webbrowser.open(f"http://127.0.0.1:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
