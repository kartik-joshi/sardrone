# Planted people: what does a person detector need from a new drone?

A study, not a tool. Real people are cut out of one drone data set and pasted ("planted") into the pictures of another.
That gives a detector new people, new ground, or both, so we can see which one helps it on a new drone.

Seven tests on four public data sets (HERIDAL, SARD, WiSARD, NOMAD), 161 trainings of one small detector (YOLO11n, 6
epochs). The rules of each test, its question and what each outcome would mean, were committed before its results
were seen. That is a local record, not a public pre-registration.

**In short.** Planting is not a better way to train a detector. New people alone did not help; new ground alone helped
in three of six cases and clearly hurt in one. New ground and new people together scored higher in all six cases, clear
in four, but that was noticed afterwards, so it is a lead, not a finding. One planned claim held with a small gain:
planted people help to estimate, without labels, how many people a detector will find in a new place.

| Test | File | Question | Result |
|---|---|---|---|
| Pilot | `pilot.py`, `flights.py` | Does planting predict the share of people a detector finds? | Development only; led to the tests below |
| People or ground | `transplant.py` | Do new people help more than new ground? (36 trainings) | Not supported: -5.3 (-10.2 to +0.2) and -12.4 (-18.2 to -6.9) points |
| Estimate without labels | `final.py`, `final_check.py` | Is the estimate better than a plain guess? (151 cases) | Supported, small: 14.2 points off against 18.0. Labelling 5 people does as well |
| Who stands where | `pairing.py` | Must new people stand on the new ground? (30 trainings) | Not supported: -0.6 (-5.2 to +3.5) and +2.4 (-3.0 to +9.1) |
| How many people | `doses.py` | Once the new ground is there, do new people add? (24 trainings) | Mixed: +9.8 (+5.7 to +14.0) and +1.0 (-2.5 to +5.0) |
| Third drone | `third.py` | WiSARD: is its ground enough? (18 trainings) | Mixed, opposite signs; the same four people throughout |
| Fair third drone | `fair.py` | NOMAD, new people in new places (18 trainings) | Mixed; the prediction from `third.py` not supported |
| Few photos | `scarce.py` | With 5 or 20 labelled photos: plant, or train on them? (35 trainings) | Undecided four times, so planting is dropped as a training method |

Differences are in points of the share of the new drone's people found at 0.25 false alarms per empty piece, with 95 %
intervals. Each file's docstring holds its rules, any change made before results, and its full result.

## Limits

One small detector, briefly trained, and three to five repeats per arm: effects under about 5 points mostly stay
undecided. Many questions and no correction for that. Test parts were reused (the HERIDAL test people in three tests,
the NOMAD test pictures in two). NOMAD's people are actors; SARD's volunteers may be in both of its halves. Empty ground
was chosen with the help of labels. The checks for unlabelled people in NOMAD were made by an AI assistant, not a person.

## Repeating it

The data sets go in `data/real/` (see the README for HERIDAL and SARD; WiSARD's one-flight sample; for NOMAD its label
files and the 583 pictures listed in `sardrone/planted/nomad_pictures.json`). Each file's docstring starts with its
commands, and `report` prints its result from the saved scores. One training takes about ten minutes on an Apple M4.
`tests/test_planted.py` checks the recipes without any data.

## Data

HERIDAL (copy by Pasi Pyrrö, Zenodo 5662351, CC BY 3.0); SARD (Sambolek and Ivasic-Kos, CC BY 4.0); WiSARD (Broyles et
al. 2023, arXiv 2309.04453); NOMAD (Russell Bernal et al., WACV 2024, arXiv 2309.09518, CC BY 4.0). From NOMAD's
metadata only the kind of place is read, none of its personal details.
