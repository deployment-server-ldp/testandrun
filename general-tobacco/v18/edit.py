"""General Tobacco Karachi — v18 "PRINT & PANEL" (cigarette pack boxing).

Source: 34.7 s, 720x1280, 30 fps, in the client's order: red cartons being folded around the packs, the flap
gluing section, the magazine of flat carton blanks, cartons sliding out onto the discharge, the inclined conveyor,
the press rollers, the boxing station pushing rows of cartons, the finished cartons. No people appear (nothing to
remove); the source's own end card and its dark frame are left out. Repeated frames filled by motion interpolation;
shaky shots stabilised; slow motion 0.7–0.97x where a shot is short. Colours only corrected.

Pace: 120 BPM (15 frames a beat). Sections are whole bars; every transition is 2 beats (1.0 s) and starts one beat
before a downbeat so its centre lands on it.
"""
FPS = 30
W, H = 1080, 1920
BPM = 120.0
BEAT = 60.0 / BPM                      # 15 frames
RED = (0.80, 0.05, 0.09)
PAPER = (0.99, 0.985, 0.975)
TDUR = {"open": 30, "collage": 30, "split": 30, "cut": 0, "cont": 0}

# (shot, source frame range used, transition in, beats, cam zoom start->end)
_S = [
    ("folding",  (0, 113),  "open",    6, (1.00, 1.05)),
    ("gluing",   (0, 74),   "cut",     6, (1.05, 1.00)),
    ("blanks",   (0, 113),  "collage", 8, (1.00, 1.06)),
    ("output",   (0, 104),  "cut",     8, (1.04, 1.00)),
    ("conveyor", (0, 102),  "split",   4, (1.00, 1.04)),
    ("rollers",  (0, 64),   "cut",     4, (1.04, 1.00)),
    ("boxing",   (0, 187),  "collage", 12, (1.00, 1.07)),
    ("finished", (0, 96),   "split",   8, (1.00, 1.05)),
    ("endblur",  (96, 109), "cont",    8, (1.05, 1.10)),   # the finished cartons carry on very slow under the logo
]

# labels: (text, shot, start beat within the shot, end: None = shot end, or (last shot, None / beat))
LABELS = [
    ("CARTON FOLDING", "folding", 0, None),
    ("FLAP GLUING", "gluing", 0, None),
    ("CARTON BLANKS", "blanks", 0, None),
    ("CARTON OUTPUT", "output", 0, None),
    ("CONVEYOR", "conveyor", 0, ("rollers", None)),
    ("PACK BOXING", "boxing", 0, None),
    ("FINISHED CARTONS", "finished", 0, None),
]
ANCHOR = {}                            # vertical crop anchor (0 top, 0.5 centre, 1 bottom)
COUNTER = None

SHOTS = []
_b = 0.0
for i, (name, (f0, f1), tin, nb, zoom) in enumerate(_S):
    tail = TDUR[_S[i + 1][2]] if i + 1 < len(_S) else 0
    need = int(round(nb * BEAT * FPS)) + tail // 2 + 1     # the outgoing shot holds its last frame for the 2nd half
    n = f1 - f0
    speed = min(1.0, (n - 1) / need)
    if speed > 0.97 and name != "endblur":
        speed = 1.0
    src = "finished" if name == "endblur" else name
    SHOTS.append(dict(i=i, name=name, src=src, f0=f0, f1=f1, n=n, b0=_b, t0=_b * BEAT, d=nb * BEAT, tin=tin,
                      zoom=zoom, speed=speed, need=need,
                      dir=("shots/" + name) if speed == 1.0 else ("slow/" + name)))
    _b += nb
TOTAL_BEATS = _b
TOTAL = TOTAL_BEATS * BEAT
BY = {s["name"]: s for s in SHOTS}

LOGO_IN = BY["endblur"]["t0"] + 0.5 * BEAT      # letters start; the first full word lands on the downbeat after
LOGO_HIT = BY["endblur"]["t0"] + 1.0 * BEAT
LOGO_SUB = BY["endblur"]["t0"] + 3.0 * BEAT     # KARACHI


def label_times():
    out = []
    for text, sname, b_in, b_out in LABELS:
        s = BY[sname]
        lead = (0.3 if s["tin"] == "open" else TDUR[s["tin"]] / FPS * 0.25) if s["tin"] in ("open", "collage", "split") and b_in == 0 else 0.0
        t_in = s["t0"] + b_in * BEAT + lead
        if isinstance(b_out, tuple):
            e = BY[b_out[0]]
            t_end = e["t0"] + (e["d"] if b_out[1] is None else b_out[1] * BEAT)
        elif b_out is None:
            t_end = s["t0"] + s["d"]
        else:
            t_end = s["t0"] + b_out * BEAT
        out.append((text, t_in, t_end))
    return out


if __name__ == "__main__":
    for s in SHOTS:
        print(f"{s['name']:9s} n={s['n']:4d} beats={s['d'] / BEAT:5.1f} t0={s['t0']:6.2f} speed={s['speed']:.2f} {s['tin']}")
    for l in label_times():
        print(f"  {l[0]:18s} {l[1]:6.2f} -> {l[2]:6.2f}  ({l[2] - l[1]:.2f}s)")
    print("TOTAL", TOTAL_BEATS, round(TOTAL, 2), "s; logo", round(LOGO_IN, 2), round(LOGO_HIT, 2), round(LOGO_SUB, 2))
