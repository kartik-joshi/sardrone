"""Offline search map: planning support for a search-and-rescue manager.

    python -m sardrone.searchmap

Distance rings give a starting probability map, searched areas update it by
Bayes' rule, and the chance that the person is not on the map is always kept.
A prototype: see docs/SEARCH_MAP.md.
"""
