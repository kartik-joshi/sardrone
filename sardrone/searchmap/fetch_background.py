"""Fetch one topographic map image, ahead of time, for use offline.

    python -m sardrone.searchmap.fetch_background "38.52, -78.435" --out training.json

This is the ONLY part of the search map that uses the internet, and the search
map itself never calls it. It asks the USGS National Map (United States only,
public domain) for one image and writes a search file that holds nothing but
that background. The square asked for is sent to USGS, so use it to prepare a
training area, not with the last known point of a real search.
"""

import argparse
import base64
import ssl
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from sardrone import coords
from sardrone.searchmap import doc as docs
from sardrone.searchmap.formats import MapError, number
from sardrone.searchmap.prob import Frame

SERVICE = "https://basemap.nationalmap.gov/arcgis/rest/services/USGSTopo/MapServer/export"
CREDIT = "USGS The National Map (public domain)"
MAX_PIXELS = 4096  # the service's own limit per side
MAX_BYTES = 30_000_000


def plan(lat: float, lon: float, width_km: float) -> tuple[dict, str]:
    """(edges in degrees, address to ask). The image is in plain latitude and
    longitude, which is what the page draws, so both sides are scaled alike."""
    half = number(width_km, 1, 40, "The width in km") * 500
    frame = Frame(lat, lon)
    west, south = frame.to_lonlat(-half, -half)
    east, north = frame.to_lonlat(half, half)
    if not west < east:
        raise MapError("A square across the 180 degree line cannot be fetched.")
    per_degree = MAX_PIXELS / max(east - west, north - south)
    size = f"{round((east - west) * per_degree)},{round((north - south) * per_degree)}"
    query = {"bbox": f"{west},{south},{east},{north}", "bboxSR": 4326, "imageSR": 4326,
             "size": size, "format": "jpg", "f": "image"}
    edges = {"west": west, "south": south, "east": east, "north": north}
    return edges, f"{SERVICE}?{urllib.parse.urlencode(query)}"


def background_doc(image: bytes, edges: dict, title: str) -> dict:
    """A new search that holds only the image."""
    url = "data:image/jpeg;base64," + base64.b64encode(image).decode()
    background = docs.make_background({"kind": "image", "name": CREDIT, "data_url": url, **edges})
    return docs.new_doc() | {"title": title, "background": background}


def trusted() -> ssl.SSLContext:
    """Python from python.org on a Mac comes without a certificate list, so use
    certifi's when it is there (it comes with many packages). Always verified."""
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def download(address: str) -> bytes:
    request = urllib.request.Request(address, headers={"User-Agent": "offline-search-map/1"})
    with urllib.request.urlopen(request, timeout=120, context=trusted()) as response:
        image = response.read(MAX_BYTES + 1)
    if len(image) > MAX_BYTES:
        raise MapError("The image is larger than 30 MB, so it was not kept.")
    return image


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m sardrone.searchmap.fetch_background",
        description="Download one USGS topographic image (United States only) for offline use.")
    parser.add_argument("place", help="middle of the square, for example \"38.52, -78.435\"")
    parser.add_argument("--width-km", type=float, default=20)
    parser.add_argument("--title", default="", help="name shown in the page")
    parser.add_argument("--out", type=Path, required=True, help="the search file to write")
    parser.add_argument("--yes", action="store_true", help="do not ask before downloading")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists already")
    if not args.out.resolve().parent.is_dir():
        parser.error(f"the folder of {args.out} does not exist")
    try:
        edges, address = plan(*coords.parse(args.place), args.width_km)
        print(f"One image of {args.width_km:g} x {args.width_km:g} km from {CREDIT}.\n{address}")
        if not args.yes and input("Download it (30 MB at most)? [y/N] ").strip().lower() != "y":
            return
        image = download(address)
        docs.write_file(args.out, docs.dumps(background_doc(image, edges, args.title)))
    except (MapError, coords.PlaceError) as error:
        parser.error(str(error))
    except (urllib.error.URLError, TimeoutError) as error:
        parser.error(f"the download failed: {error}")
    print(f"{len(image) / 1e6:.1f} MB saved. In the search map press Open search file and pick {args.out}")


if __name__ == "__main__":
    main()
