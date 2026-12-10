"""General Tobacco Karachi — v7 "SPLIT PANEL".

Source: 'Cigarette Manufacturers Driving Industrial Production Excellence' (64.3 s, 720x1280, 30 fps): company
exterior / lobby / plaque / brand displays, then a full packer line (hopper -> collation -> foil -> inner frame ->
blanks -> forming -> discharge). The source's own teaser montage (0-4.5 s), dip-to-black transitions and end card are
skipped; shots with people are dropped (portrait photo, wide hall with operators) or reframed (hopper, CLASSIC strip).
Client note: keep the video's own colours — no grade, no vignette.
"""
FPS = 30
W, H = 1080, 1920
BPM = 140
BEAT = 60.0 / BPM
RED = (0.80, 0.05, 0.09)
PAPER = (0.99, 0.985, 0.975)

# (name, src_f0, src_f1, beats, transition_in, label, crop (cx, cy, zoom) start->end)
_S = [
    ("exterior", 142, 166, 2, None,     None,            ((0.5, 0.5, 1.00), (0.5, 0.5, 1.04))),
    ("lobby",    167, 191, 2, "cut",    None,            ((0.40, 0.5, 1.28), (0.40, 0.5, 1.24))),   # person outside the door cropped
    ("plaque",   221, 269, 4, "push",   None,            ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05))),
    ("cabinet",  271, 319, 4, "panels", "OUR BRANDS",    ((0.5, 0.5, 1.00), (0.5, 0.5, 1.04))),
    ("patriot",  321, 368, 4, "cut",    "OUR BRANDS",    ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00))),
    ("bosqu",    370, 418, 4, "split",  "OUR BRANDS",    ((0.5, 0.5, 1.00), (0.5, 0.5, 1.04))),
    ("royal",    420, 468, 4, "cut",    "OUR BRANDS",    ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00))),
    ("hopper",   518, 567, 4, "panels", "HOPPER FEED",   ((0.60, 0.52, 1.24), (0.60, 0.50, 1.20))),
    ("channels", 569, 615, 4, "panels", "COLLATION",     ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05))),
    ("drum",     617, 665, 2, "cut",    "COLLATION",     ((0.5, 0.5, 1.03), (0.5, 0.5, 1.00))),
    ("vchannel", 667, 718, 4, "push",   "COLLATION",     ((0.5, 0.5, 1.00), (0.5, 0.5, 1.04))),
    ("wheel",    720, 768, 2, "cut",    "COLLATION",     ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00))),
    ("rail",     770, 818, 2, "cut",    "COLLATION",     ((0.5, 0.5, 1.00), (0.5, 0.5, 1.03))),
    ("foilunit", 820, 867, 4, "panels", "FOIL WRAPPING", ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05))),
    ("reel",     869, 918, 4, "split",  "FOIL WRAPPING", ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00))),
    ("folding",  920, 967, 2, "cut",    "FOIL WRAPPING", ((0.5, 0.5, 1.00), (0.5, 0.5, 1.03))),
    ("whitemech", 969, 1016, 2, "panels", "INNER FRAME", ((0.5, 0.5, 1.03), (0.5, 0.5, 1.00))),
    ("belts",   1069, 1116, 4, "cut",    "INNER FRAME",   ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05))),
    ("yellow",  1118, 1166, 4, "push",   "INNER FRAME",   ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00))),
    ("frame2",  1168, 1216, 2, "cut",    "INNER FRAME",   ((0.5, 0.5, 1.00), (0.5, 0.5, 1.03))),
    ("blanks",  1318, 1365, 4, "panels", "BLANK FEED",    ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05))),
    ("pulley",  1367, 1417, 2, "cut",    "BLANK FEED",    ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00))),
    ("rod",     1419, 1471, 4, "split",  "BLANK FEED",    ((0.5, 0.5, 1.00), (0.5, 0.5, 1.04))),
    ("strip",   1578, 1612, 4, "cut",    "BLANK FEED",    ((0.38, 0.60, 1.45), (0.38, 0.58, 1.40))),
    ("curve",   1635, 1680, 4, "panels", "PACK FORMING",  ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05))),
    ("turret",  1704, 1752, 4, "push",   "PACK FORMING",  ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00))),
    ("discharge", 1776, 1852, 8, "panels", "DISCHARGE",   ((0.5, 0.5, 1.00), (0.5, 0.48, 1.07))),
]
SHOTS = []
_b = 0
for i, (name, f0, f1, nb, tin, lab, crop) in enumerate(_S):
    SHOTS.append(dict(i=i, name=name, f0=f0, f1=f1, b0=_b, t0=_b * BEAT, d=nb * BEAT, tin=tin, label=lab, crop=crop))
    _b += nb
TOTAL_BEATS = _b
TOTAL = TOTAL_BEATS * BEAT

HEADLINE = ["DRIVING", "INDUSTRIAL", "PRODUCTION", "EXCELLENCE"]
HEAD_BEATS = [0.15, 1.0, 2.0, 3.0]     # each word lands on a beat
HEAD_OUT = 7.3 * BEAT
LOGO_IN = SHOTS[-1]["t0"] + 2 * BEAT
LOGO_HIT = LOGO_IN + 1 * BEAT
