"""Distance-ring statistics, copied from published tables that can be opened.

Every number below was read from the cited page (checked 2026-12-08). Rows
with fewer than 15 cases are left out, the rule the Australian report uses
for its own tables. Distances are straight-line km from the last known point
within which 25 %, 50 %, 75 % and 95 % of the people were found.

To add a category, add its source first. Never fill in a number from memory.
"""

from dataclasses import asdict, dataclass

SHARES = (0.25, 0.50, 0.75, 0.95)
MIN_CASES = 15


@dataclass(frozen=True)
class Source:
    id: str
    citation: str
    url: str
    note: str


@dataclass(frozen=True)
class Category:
    id: str
    label: str
    source: str
    where: str  # table and page in the source
    source_name: str  # the row or column name the source uses
    cases: int
    km: tuple[float, float, float, float]


SOURCES = {
    s.id: s
    for s in (
        Source(
            "au2006",
            "Twardy, C. R., Koester, R., Gatt, R. (2006). Missing Person Behaviour: "
            "An Australian Study. Final Report to the Australian National SAR Council, "
            "7 July 2006.",
            "https://esf.com.au/wp-content/uploads/2017/03/RobertGatt2002VicPol.pdf",
            "Australian cases without a motor vehicle. Cases = those reporting a distance.",
        ),
        Source(
            "no2016",
            "Lie, O., Skår, K. (2016). Lost person behaviour: Evidence based statistical "
            "analysis particular to Norway. Norwegian Search and Rescue Dogs; slides "
            "hosted by the International Commission for Alpine Rescue.",
            "https://www.alpine-rescue.org/system/production/article/documents/file/003/618/"
            "a12fc58f42105f3fdd10fef91d3ad8721702aee221699601a7db9456d5b20cd2/"
            "20161020-TER-006-NKH-Call-out-Skar.pdf",
            "Call-outs of Norwegian search dogs, so a selected set of searches. "
            "Cases = number of call-outs. Slides, not a reviewed paper.",
        ),
    )
}

_T28 = "Table 2.8, p. 32"
_T33 = "Table 3.3, p. 49"
_S10 = "slide 10"

CATEGORIES = {
    c.id: c
    for c in (
        Category("au-hiker", "Hiker", "au2006", _T28, "Hiker", 72, (1.5, 3.2, 8.1, 17.4)),
        Category("au-hiker-single", "Hiker, alone", "au2006", _T33, "Single", 38,
                 (1.1, 2.7, 6.0, 15.0)),
        Category("au-hiker-group", "Hikers, in a group", "au2006", _T33, "Group", 34,
                 (2.0, 4.0, 10.0, 17.4)),
        Category("au-child", "Child", "au2006", _T28, "Child", 34, (0.6, 1.1, 2.0, 5.0)),
        Category("au-dementia", "Person with dementia", "au2006", _T28, "Dementia", 30,
                 (0.5, 1.3, 4.0, 28.2)),
        Category("au-despondent", "Despondent person", "au2006", _T28, "Despondent", 23,
                 (0.6, 1.4, 2.0, 23.5)),
        Category("au-mental-illness", "Person with severe mental illness", "au2006", _T28,
                 "Psychotic", 17, (0.5, 1.0, 3.8, 10.2)),
        Category("au-all", "Any missing person", "au2006", "Table 2.2, p. 11", "DistFrLKP",
                 238, (1.0, 2.0, 6.0, 20.0)),
        Category("no-hiker", "Hiker", "no2016", _S10, "Hiker", 49, (0.64, 1.71, 3.35, 14.85)),
        Category("no-dementia", "Person with dementia", "no2016", _S10, "Dementia", 103,
                 (0.27, 0.80, 3.15, 9.05)),
        Category("no-despondent", "Despondent person", "no2016", _S10, "Suicidal/Despondent",
                 197, (0.37, 0.98, 2.50, 8.54)),
        Category("no-all", "Any missing person", "no2016", _S10, "All", 437,
                 (0.37, 1.17, 2.78, 9.90)),
    )
}


def catalogue() -> dict:
    """Categories and sources as plain data for the page."""
    return {
        "sources": {k: asdict(s) for k, s in SOURCES.items()},
        "categories": [asdict(c) for c in CATEGORIES.values()],
    }
