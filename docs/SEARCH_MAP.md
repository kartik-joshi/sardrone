# Search map (prototype)

An offline map for a search manager. It turns the last known point and the
kind of missing person into a probability map, lowers the chance where teams
have searched, and shows which areas hold the most chance now.

**It is a prototype to get feedback on, not a tool to rely on in a real
search.** It supports planning beside the team's own procedures. It does not
control a drone. A searched area is never "cleared": its chance only gets
smaller.

![The search map with distance rings, one searched area and the areas worth searching next](images/search_map.jpg)

*The invented demo case: distance rings for a hiker, one area searched carefully (hatched), and the
areas worth searching next (numbered). Every place and name in it is made up.*

## Start it

From the repository folder, with the project's Python environment:

```bash
PYTHONPATH=. .venv/bin/python -m sardrone.searchmap
```

The page opens at `http://127.0.0.1:8851/`. It needs no internet, only Python
and NumPy (already a dependency). Stop it with Ctrl-C.

| Option | Meaning |
|---|---|
| `--file search.json` | Keep the search in this file: opened if it exists, saved after every change. Without it, a new file is made in `Search maps` in your home folder. |
| `--no-save` | Write no file. Everything is gone when the program stops, unless you use **Save search file**. |
| `--port 9000` | Another port, if 8851 is taken. |
| `--no-browser` | Do not open the page by itself. |

Starting a new search or opening another one first copies the
old one to `search.before-<time>.json` in the same folder. The file holds
names, notes and places in plain text, so treat it as confidential; on a Mac or
Linux only your user account can read it. A file can be open in one program at
a time. So far the tool has only been run on a Mac.

**Coordinates** can be typed as decimal degrees, degrees and minutes (and
seconds), UTM, or MGRS / USNG, always WGS84. The page shows the same point in the
other notations, so a typing error is easier to see. Text that could mean two places
is refused. In UTM the letter after the zone is the MGRS band (`33T`), never N
or S for north or south.

## A 5-minute demo

Everything in it is invented, and the "terrain" is placed in the open Pacific
so that nobody takes it for a real place.

1. **The point (30 s).** Press **invented demo area**, then **Click it on the
   map**, and click the trailhead in the middle. Typing coordinates works too.
2. **The person (1 min).** Choose *Hiker (72 cases)*. Read the source under
   the menu aloud: half of those hikers were found within 3.2 km, a quarter
   beyond 8.1 km. Point at **not on this map: 20 %**. Switch to *Child* to see
   the map shrink, then back.
3. **A search (1 min).** Press **Sample area**, choose *Careful search*, press
   **Add**. The area held about 8.4 % and now holds 2.7 %, everything else
   rose, and so did "not on this map". Then press **Sample GPX track**, type
   how many metres the team covered on each side, choose *Quick look*, **Add**.
4. **Change your mind (30 s).** Press **Undo** and **Redo**. Press **Edit** on
   the first area and type your own detection value.
5. **Where next (1 min).** Read the list in section 4. Several areas tie,
   because a ring is equally likely all around. Ask the team: what would you
   need to see here to trust or reject a suggestion?
6. **Clues (30 s).** Press **Sample flags** and hover over the square pin: the
   camera was there, not the person. The numbers did not move. Add a sighting.
7. **Keep it (30 s).** **Save search file**, **New search**, **Open search
   file**. Then **Export GeoJSON**.

Good questions for the team: Who would type this in during a search? Which
distance table do you use today? How do you decide on a detection value?

## How the numbers are made

**Starting map.** The published table gives the distances within which 25, 50,
75 and 95 % of people were found. Each ring gets its share (25, 25, 25, 20 %),
spread evenly over its area. The last 5 % has no published outer limit, so it
is not drawn; it counts as "not on this map", together with any part of a ring
that lies off the window. The window fits the category but is at most 20 km
wide by default (up to 40 km by choice).

**After a search** with probability of detection *p* that found nobody, the
chance in the searched part is multiplied by 1 - *p*. Then everything,
including "not on this map", is divided by the new total, so it always adds up
to 100 %. This is Bayes' rule, the standard method of search theory. A track
counts as a strip of the width you give. Detection is limited to 1 to 99 %.

**Worth searching next** are the squares of the chosen size that hold the most
chance and do not overlap. Equal ones are listed nearest first.

**Undo and editing.** The map is always recomputed from the list of entries,
so removing an entry gives exactly the map you would have had without it.

**Pins and photo flags never change the probabilities.** What a sighting is
worth is a judgement for the search manager.

Why simple rings and not a learned model: the numbers are published, a search
manager can check them by hand, and no training data is needed.

## Sources

Both documents were opened and their tables read on 2026-12-08. The app shows
the citation and the number of cases for the chosen category.

| Source | Used for |
|---|---|
| Twardy, C. R., Koester, R., Gatt, R. (2006). [Missing Person Behaviour: An Australian Study](https://esf.com.au/wp-content/uploads/2017/03/RobertGatt2002VicPol.pdf). Final Report to the Australian National SAR Council. Tables 2.2, 2.8 and 3.3. | Hiker (all, alone, in a group), child, dementia, despondent, severe mental illness (the report's "Psychotic"), any missing person |
| Lie, O., Skår, K. (2016). [Lost person behaviour: Evidence based statistical analysis particular to Norway](https://www.alpine-rescue.org/system/production/article/documents/file/003/618/a12fc58f42105f3fdd10fef91d3ad8721702aee221699601a7db9456d5b20cd2/20161020-TER-006-NKH-Call-out-Skar.pdf). Norwegian Search and Rescue Dogs, slide 10. | Hiker, dementia, despondent, any missing person |

Rows with fewer than 15 cases are left out, which is the Australian report's
own rule. That removes hunters, autistic people and others. Neither document
states a licence; only the few numbers needed are repeated, with the citation.

Not included: the tables in Koester's book *Lost Person Behavior* (2008),
which many teams use. They are in a book that is sold, not openly published.
A team that owns it can type its numbers under *Type my own distances*.

## What teams already have, and what this adds

Read from the tools' own pages on 2026-12-08. "Not stated" means the pages
read do not mention it, not that the tool cannot do it.

| Tool | What its pages say |
|---|---|
| CalTopo / SARTopo | [Range rings](https://training.caltopo.com/all_users/objects/other-objects) at distances you type. [Search assignments](https://training.caltopo.com/firstresponse/basics/sarobj) with detection marked low, medium or high. [Import and export](https://training.caltopo.com/all_users/import-export) of GPX, KML and GeoJSON. Offline through the [phone app](https://training.caltopo.com/all_users/mobile/offline) (paid) or the [desktop program](https://training.caltopo.com/all_users/desktop) (subscription). Updating a probability map: not stated. |
| Incident Commander Pro | A [planning page](http://sartechnology.ca/sartechnology/ST_ICPro7Planning.htm) with a calculator for coverage and probability of detection. Updating a probability map: not stated. |
| CASIE III | A [DOS program from the 1990s](https://archive.math.arizona.edu/dsl/casie/whatis.htm) for search-theory calculations, including the influence of clues. |
| IGT4SAR | [Scripts](https://github.com/dferguso/IGT4SAR) for a search-and-rescue map template. The README does not describe the features. |
| MapScore | [Scores probability maps](https://github.com/ctwardy/mapscore) against past cases. Research, not planning. |

**What this adds:** one free, offline page where the rings, the searched areas
and the chance that the person is *not on the map* are one calculation that
updates with every entry, with the source of every distance on screen. The
method is not new.

**What it does not add:** CalTopo does maps, teams, live tracking, printing
and sharing far better. This is meant to sit beside such a tool and exchange
GeoJSON with it, not to replace it. Import of our export into CalTopo has not
been tried.

## Limits

- **Never used in a search, never tested on real cases, not reviewed by a SAR
  professional.**
- **The three ready-made detection values (30, 50, 70 %) are stand-ins chosen
  for this prototype.** They are not measurements. Real detection depends on
  ground, spacing, light, clothing and whether the person can answer.
- **No terrain.** Roads, trails, water, cliffs and slope change neither the
  map nor the suggestions. A suggestion can be in a lake.
- **Small, old or selected samples.** 17 to 238 Australian cases per category,
  and Norwegian call-outs of search dogs. Other countries and ground differ.
- **The person is assumed not to move**, and searches to be independent. Two
  searches that miss for the same reason (thick brush) lower the chance too much.
- **Only the map is updated.** Searching off the window or beyond the last
  ring has no effect; the page says so for that entry.
- **The edges are approximate.** The grid has 200 x 200 cells (100 m at 20 km),
  and the flat map is off by up to about 0.3 % of the distance at 60 degrees
  latitude. Latitudes above 80 degrees are refused.
- **Photo flags:** a newer file from the same photo review replaces its earlier
  flags. Flags from other programs are only updated and added, so press **Remove
  all photo flags** first if some were withdrawn there.
- **One search, one computer.** No accounts and no sharing between laptops.
- **Background images** must have north up and straight latitude/longitude
  edges, which you type.

## A real map background

The search map never uses the internet. One separate command fetches a
topographic image **ahead of time**, for areas in the United States:

```bash
PYTHONPATH=. .venv/bin/python -m sardrone.searchmap.fetch_background "38.52, -78.435" --out ~/area.json
```

It shows what it will download and asks first. Then press **Open search file**
in the page and pick that file: it holds only the background. `--width-km`
changes the size (20 by default, 40 at most). **Hide colours** shows the map
without the probabilities.

- **Source:** the USGS National Map, [free and in the public
  domain](https://www.usgs.gov/faqs/what-are-terms-uselicensing-map-services-and-data-national-map).
  The credit USGS asks for is shown under *Map background*.
- **Size:** 3.8 MB for the 20 x 20 km test area, Shenandoah National Park in
  Virginia. That area is a public park picked for the demo. It has no link to a
  team or a case, and the image is not in this repository.
- **Detail:** about 5 m per pixel at 20 km, so it blurs when zoomed in far.
- **Privacy:** the square asked for is sent to USGS. Prepare a training area
  this way, not the last known point of a real search.
- **Put an invented case on a real map with care:** say so in the name of the
  search, so that nobody takes a screenshot for a real one.

Outside the United States, OpenStreetMap trails and roads could be imported as
GeoJSON. The [licence is ODbL](https://www.openstreetmap.org/copyright): credit
is required. Its standard map tiles may [not be downloaded for offline
use](https://operations.osmfoundation.org/policies/tiles/). There is no command
for this yet.

## For developers

`rings.py` holds the published numbers, `prob.py` the maths, `doc.py` the saved
document with undo, `formats.py` GeoJSON and GPX, `server.py` the local server,
`static/` the page. `fetch_background.py`
is the one part that goes online, and nothing else calls it. The server listens on 127.0.0.1 only, refuses requests from
other web pages, and its content policy stops the page from loading anything
from elsewhere.

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/test_searchmap.py
```

Photo flags are a GeoJSON FeatureCollection of Points with the properties
`photo`, `confidence`, `status` ("confirmed", "unsure", "rejected", "unreviewed"),
`time` (ISO 8601 or null) and `position_kind` ("camera" or "ground"). Optional: the
property `camera` (text on where the camera looked), and `review` beside `features`,
an id that lets a newer file replace the earlier flags.
