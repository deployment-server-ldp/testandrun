"""General Tobacco Karachi — v8 "REEL TO REEL" (Patriot line).

Source: 'Cigarette Manufacturers Process' (56.2 s, 1080x1920 HEVC, 30 fps, hand-held, silent): maker bobbin ->
cigarette flow -> tray filling -> packer -> foil -> Patriot blanks -> pack forming -> conveyor -> quality check ->
cello wrapping -> heat sealing -> cartoning -> case packing -> stock -> Patriot pack in hand.
Client: show the full reel, keep the people (added on purpose), no colour-theme change (only corrective colour),
fix the hand-held jerks.  prep.py removes the source's duplicated (stutter) frames, re-times with motion
interpolation and stabilises every shot; render_video.py applies a per-shot neutral colour correction.
"""
FPS = 30
W, H = 1080, 1920
BPM = 118
BEAT = 60.0 / BPM
RED = (0.80, 0.05, 0.09)
PAPER = (0.99, 0.985, 0.975)

SEGMENTS = [  # (name, src_f0, src_f1, vid.stab smoothing) — source shots as cut in the uploaded video
    ("bobbin", 0, 68, 20), ("pulleys", 69, 123, 20), ("channel", 124, 199, 20), ("hopper", 200, 258, 20),
    ("tray", 259, 351, 20), ("packer", 352, 455, 20), ("foil", 456, 540, 20), ("blanks", 541, 610, 20),
    ("frame", 611, 678, 20), ("forming", 679, 756, 20), ("packsout", 757, 836, 20), ("conveyor", 837, 910, 20),
    ("closeup", 911, 973, 20), ("belt", 974, 1034, 20), ("whip", 1035, 1092, 20), ("cello", 1093, 1174, 20),
    ("sealing", 1175, 1307, 20), ("carton", 1308, 1469, 20), ("case", 1470, 1530, 20), ("stock", 1531, 1598, 20),
    ("hero", 1599, 1685, 20),
]
TDUR = {"iris": 14, "clock": 14, "zoom": 10, "cut": 0, "open": 16}

# (dir under shots/, first usable frame, last usable frame (1-based, inclusive; None = all), transition in, label,
#  camera move (cx, cy, zoom) start -> end, focus point of the incoming transition (hub / reel centre))
_S = [
    ("bobbin",   1, None, "open",  "CIGARETTE MAKING", ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05)), (0.47, 0.44)),
    ("pulleys",  1, None, "cut",   "CIGARETTE MAKING", ((0.5, 0.5, 1.05), (0.5, 0.5, 1.00)), (0.5, 0.5)),
    ("channel",  1, None, "clock", "CIGARETTE FLOW",   ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05)), (0.5, 0.5)),
    ("hopper",   1, None, "iris",  "TRAY FILLING",     ((0.5, 0.5, 1.05), (0.5, 0.5, 1.00)), (0.60, 0.42)),
    ("tray",     1, None, "cut",   "TRAY FILLING",     ((0.5, 0.5, 1.00), (0.5, 0.5, 1.04)), (0.5, 0.5)),
    ("packer",   1, None, "zoom",  "PACKER HOPPER",    ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00)), (0.5, 0.45)),
    ("foil",     1, None, "iris",  "FOIL WRAPPING",    ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05)), (0.62, 0.18)),
    ("blanks",   1, None, "clock", "BLANK FEED",       ((0.5, 0.5, 1.05), (0.5, 0.5, 1.00)), (0.5, 0.5)),
    ("frame",    1, None, "zoom",  "PACK FORMING",     ((0.5, 0.5, 1.00), (0.5, 0.5, 1.04)), (0.5, 0.5)),
    ("forming",  1, None, "cut",   "PACK FORMING",     ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00)), (0.5, 0.5)),
    ("packsout", 1, None, "cut",   "PACK FORMING",     ((0.5, 0.5, 1.00), (0.5, 0.5, 1.04)), (0.5, 0.5)),
    ("conveyor", 1, None, "iris",  "CONVEYING",        ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00)), (0.5, 0.40)),
    ("closeup",  1, None, "cut",   "CONVEYING",        ((0.5, 0.5, 1.00), (0.5, 0.5, 1.04)), (0.5, 0.5)),
    ("belt",     1, None, "clock", "QUALITY CHECK",    ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00)), (0.5, 0.5)),
    ("whip_raw", 1, None, "cut",   "QUALITY CHECK",    ((0.5, 0.5, 1.00), (0.5, 0.5, 1.03)), (0.5, 0.5)),
    ("cello",    1, None, "iris",  "CELLO WRAPPING",   ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05)), (0.64, 0.30)),
    ("sealing",  1, None, "zoom",  "HEAT SEALING",     ((0.5, 0.5, 1.05), (0.5, 0.5, 1.00)), (0.5, 0.5)),
    ("carton",   1, None, "clock", "CARTON PACKING",   ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05)), (0.5, 0.5)),
    ("case",     1, None, "zoom",  "CASE PACKING",     ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00)), (0.5, 0.5)),
    ("stock_slow", 1, None, "iris",  "READY STOCK",      ((0.5, 0.5, 1.00), (0.5, 0.5, 1.04)), (0.5, 0.5)),
    ("hero_slow", 1, None, "clock", None,              ((0.5, 0.5, 1.00), (0.5, 0.47, 1.06)), (0.5, 0.5)),
]
SRC_LEN = {s[0]: s[2] - s[1] + 1 for s in SEGMENTS}
SRC_LEN["hero_slow"] = 142          # hero re-timed to 0.6x with motion interpolation
SRC_LEN["whip_raw"] = 58           # fast packs: interpolation ghosted, keep the original frames
SRC_LEN["stock_slow"] = 77         # steady first 34 frames at 0.42x (the rest is a blurred swing)

SHOTS = []
_b = 0.0
for i, (name, a, z, tin, lab, cam, foc) in enumerate(_S):
    n = (z or SRC_LEN[name]) - a + 1
    tail = TDUR[_S[i + 1][3]] if i + 1 < len(_S) else 0
    nb = int(((n - tail - 1) / FPS) / (BEAT / 4)) / 4          # whole 16th-notes that fit, keeping a transition tail
    if i == len(_S) - 1:
        nb = 9.0
    SHOTS.append(dict(i=i, name=name, a=a, n=n, b0=_b, t0=_b * BEAT, d=nb * BEAT, tin=tin, label=lab, cam=cam,
                      foc=foc))
    _b += nb
TOTAL_BEATS = _b
TOTAL = TOTAL_BEATS * BEAT

# label groups, numbered in order
GROUPS = []
for s in SHOTS:
    if s["label"] and (not GROUPS or GROUPS[-1][0] != s["label"]):
        GROUPS.append([s["label"], s["i"], s["i"]])
    elif s["label"]:
        GROUPS[-1][2] = s["i"]

LOGO_IN = SHOTS[-1]["t0"] + 2 * BEAT
LOGO_HIT = LOGO_IN + 1 * BEAT

if __name__ == "__main__":
    for s in SHOTS:
        print(f"{s['name']:10s} b0={s['b0']:6.1f} beats={s['d'] / BEAT:4.1f} t0={s['t0']:6.2f} n={s['n']} need={s['d'] * FPS:.0f} {s['tin']} {s['label']}")
    print("TOTAL", TOTAL_BEATS, "beats", round(TOTAL, 2), "s", len(GROUPS), "labels")
