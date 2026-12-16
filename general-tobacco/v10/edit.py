"""General Tobacco Karachi — v10 "SPLIT-FLAP" (Golden Bay Gold line).

Source: 'Cigarette Manufacturers Process' (77.6 s, 1080x1920 HEVC, 30 fps, hand-held, 22 shots): packer hopper,
collation drum, inner frame, control panel, blanks, foil, pack forming, cello turret, quality check, transfer,
heat sealing, cartoner, case packing, finished packs, Golden Bay pack in hand, stacked cases.
Client: full reel, keep people, colours only corrected, fix the shaking hand, professional transitions.
prep.py drops the source's duplicated (stutter) frames, re-times with motion interpolation and stabilises each shot.
"""
FPS = 30
W, H = 1080, 1920
BPM = 174
BEAT = 60.0 / BPM
RED = (0.80, 0.05, 0.09)
PAPER = (0.99, 0.985, 0.975)

SEGMENTS = [  # (name, src_f0, src_f1, vid.stab smoothing)
    ("hopper", 0, 64, 30), ("drum", 65, 133, 30), ("arm", 134, 208, 30), ("hmi", 209, 266, 30),
    ("blanks", 267, 305, 30), ("pull", 306, 376, 30), ("foil", 377, 656, 30), ("rollers", 657, 801, 30),
    ("forming", 802, 888, 30), ("packs", 889, 972, 30), ("wheel", 973, 1076, 30), ("turret", 1077, 1167, 30),
    ("belt", 1168, 1299, 30), ("channels", 1300, 1402, 30), ("sealing", 1403, 1542, 30), ("cartoner", 1543, 1664, 30),
    ("carton", 1668, 1786, 30), ("output", 1787, 1956, 30), ("case", 1957, 2020, 30), ("pallet", 2021, 2141, 30),
    ("hand1", 2142, 2184, 30), ("hand2", 2186, 2273, 30), ("cases", 2275, 2326, 30),
]
TDUR = {"open": 16, "cube": 16, "whip": 10, "punch": 0}

# (shot dir, first frame, last frame or None, transition in, label, camera (cx, cy, zoom) start -> end)
_S = [
    ("hopper",   1, None, "open",  "HOPPER FEED",    ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05))),
    ("drum",     1, None, "whip",  "COLLATION",      ((0.5, 0.5, 1.05), (0.5, 0.5, 1.00))),
    ("arm",      1, None, "cube",  "INNER FRAME",    ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05))),
    ("hmi",      1, None, "whip",  None,  ((0.5, 0.42, 1.04), (0.5, 0.42, 1.00))),
    ("blanks_slow", 1, None, "cube",  "BLANK FEED",     ((0.5, 0.5, 1.00), (0.5, 0.5, 1.04))),
    ("pull",     1, None, "whip",  "INNER FRAME",    ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00))),
    ("foil",     1, 140,  "cube",  "FOIL WRAPPING",  ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05))),
    ("foil",     141, None, "punch", "FOIL WRAPPING", ((0.45, 0.55, 1.22), (0.47, 0.55, 1.16))),
    ("rollers",  1, None, "punch", "FOIL WRAPPING",  ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05))),
    ("forming",  1, None, "cube",  "PACK FORMING",   ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00))),
    ("packs",    1, None, "punch", "PACK FORMING",   ((0.5, 0.5, 1.00), (0.5, 0.5, 1.04))),
    ("wheel",    1, None, "punch", "PACK FORMING",   ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00))),
    ("turret",   1, None, "cube",  "CELLO WRAPPING", ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05))),
    ("belt",     1, None, "whip",  "QUALITY CHECK",  ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00))),
    ("channels", 1, None, "whip",  "PACK TRANSFER",  ((0.5, 0.5, 1.00), (0.5, 0.5, 1.04))),
    ("sealing",  1, None, "cube",  "HEAT SEALING",   ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00))),
    ("cartoner", 1, None, "cube",  "CARTON PACKING", ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05))),
    ("carton",   1, None, "punch", "CARTON PACKING", ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00))),
    ("output",   1, None, "punch", "CARTON PACKING", ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05))),
    ("case",     1, None, "whip",  "CASE PACKING",   ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00))),
    ("pallet",   1, None, "cube",  "FINISHED PACKS", ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05))),
    ("hand1",    1, None, "whip",  "GOLDEN BAY",     ((0.5, 0.5, 1.03), (0.5, 0.5, 1.00))),
    ("hand2",    1, None, "punch", "GOLDEN BAY",     ((0.5, 0.5, 1.00), (0.5, 0.5, 1.04))),
    ("cases_slow", 1, None, "cube", None,            ((0.5, 0.55, 1.00), (0.5, 0.58, 1.07))),
]
SRC_LEN = {s[0]: s[2] - s[1] + 1 for s in SEGMENTS}
SRC_LEN["blanks_slow"] = 62         # fast pan over the blanks at 0.6x so the label can be read
SRC_LEN["cases_slow"] = 97          # steady end of the stacked cases re-timed to 0.27x for the logo

SHOTS = []
_b = 0.0
Q = 0.5                               # cuts land on 8th notes
for i, (name, a, z, tin, lab, cam) in enumerate(_S):
    n = (z or SRC_LEN[name]) - a + 1
    tail = TDUR[_S[i + 1][3]] if i + 1 < len(_S) else 0
    nb = int(((n - tail - 2) / FPS) / (BEAT * Q)) * Q
    if i == len(_S) - 1:
        nb = int(((n - 2) / FPS) / (BEAT * Q)) * Q
    SHOTS.append(dict(i=i, name=name, a=a, n=n, b0=_b, t0=_b * BEAT, d=nb * BEAT, tin=tin, label=lab, cam=cam))
    _b += nb
TOTAL_BEATS = _b
TOTAL = TOTAL_BEATS * BEAT

GROUPS = []
for s in SHOTS:
    if not s["label"]:
        continue
    if GROUPS and GROUPS[-1][0] == s["label"] and GROUPS[-1][2] == s["i"] - 1:
        GROUPS[-1][2] = s["i"]
    else:
        GROUPS.append([s["label"], s["i"], s["i"]])

LOGO_IN = SHOTS[-1]["t0"] + 2 * BEAT
LOGO_HIT = LOGO_IN + 4 * BEAT

if __name__ == "__main__":
    for s in SHOTS:
        print(f"{s['name']:10s} a={s['a']:4d} n={s['n']:4d} beats={s['d'] / BEAT:5.1f} t0={s['t0']:6.2f} {s['tin']:6s} {s['label']}")
    print("TOTAL", TOTAL_BEATS, round(TOTAL, 2), "s", len(GROUPS), "labels")
