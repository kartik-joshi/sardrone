"""python -m sardrone.searchmap [--file search.json | --no-save] [--port 8851] [--no-browser]"""

import argparse
import time
import webbrowser
from pathlib import Path

from sardrone.searchmap.doc import Session
from sardrone.searchmap.server import make_server


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m sardrone.searchmap", description=(
        "Offline search map (prototype, planning support only). Serves a page to this "
        "computer alone; nothing is sent to the internet."))
    parser.add_argument("--file", type=Path, help=(
        "keep the search in this file: opened if it exists, saved after every change "
        "(default: a new file in the folder 'Search maps' in your home folder)"))
    parser.add_argument("--no-save", action="store_true", help=(
        "write no file: everything is gone when this stops, unless you save in the page"))
    parser.add_argument("--port", type=int, default=8851)
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    args = parser.parse_args()
    if args.file and args.no_save:
        parser.error("use --file or --no-save, not both")
    if not args.file and not args.no_save:
        folder = Path.home() / "Search maps"
        folder.mkdir(exist_ok=True)
        args.file = folder / time.strftime("search-%Y%m%d-%H%M%S.json")
    if args.file and not args.file.resolve().parent.is_dir():
        parser.error(f"the folder of {args.file} does not exist")
    try:
        server = make_server(Session(args.file), args.port)
    except ValueError as error:  # MapError, or the file is open elsewhere
        parser.error(f"{args.file}: {error}")
    except OSError as error:
        parser.error(f"cannot start on port {args.port} ({error.strerror}); try --port")
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Search map: {url}  (Ctrl-C to stop)", flush=True)
    if args.file:
        print(f"Every change is saved. To go on later: --file '{args.file}'", flush=True)
    else:
        print("Nothing is saved: use Save in the page before you stop this.", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
