"""General Tobacco Karachi — v17 "STRETCH & LOUPE" (cigarette making machine).

Source: 76.1 s, 1440x2560 HEVC, 30 fps, four long handheld takes in the client's order: the operator threading paper
at the machine (kept — the client wants the people in), the paper path and rod-forming section, the filter hopper,
the tipping rollers and drums, the transfer drum close up, the pan down to the output, the cigarettes on the
conveyor, the curve, the cigarettes behind glass in the mass-flow chute and the delivery. Shots cut at 1080x1920 with
Lanczos; nearly all at real speed (no slow motion needed); long repeats trimmed. Colours only corrected.

Pace: 112.5 BPM (16 frames a beat). Sections are whole bars; every transition is 2 beats (1.07 s) and starts one
beat before a downbeat so its centre lands on it.
"""
FPS = 30
W, H = 1080, 1920
BPM = 112.5
BEAT = 60.0 / BPM                      # 16 frames
RED = (0.80, 0.05, 0.09)
PAPER = (0.99, 0.985, 0.975)
TDUR = {"open": 32, "stretch": 32, "loupe": 32, "cut": 0, "cont": 0}

# (shot, source frame range used, transition in, beats, cam zoom start->end)
_S = [
    ("thread",    (0, 54),    "open",    4, (1.00, 1.05)),
    ("gears",     (0, 94),    "cut",     4, (1.04, 1.00)),
    ("garniture", (0, 140),   "stretch", 7, (1.00, 1.05)),
    ("hopper",    (0, 108),   "cut",     5, (1.05, 1.00)),
    ("rollers",   (0, 100),   "loupe",   5, (1.00, 1.05)),
    ("drums",     (0, 112),   "cut",     5, (1.04, 1.00)),
    ("wheel",     (0, 54),    "cut",     2, (1.00, 1.03)),
    ("tipping",   (0, 190),   "stretch", 8, (1.00, 1.07)),
    ("output",    (0, 182),   "cut",     8, (1.03, 1.00)),
    ("belt",      (0, 210),   "loupe",   8, (1.00, 1.06)),
    ("belt2",     (0, 200),   "cut",     4, (1.04, 1.00)),
    ("curve",     (0, 100),   "cut",     4, (1.00, 1.03)),
    ("chute",     (0, 172),   "stretch", 8, (1.00, 1.06)),
    ("delivery",  (0, 130),   "cut",     8, (1.03, 1.00)),
    ("endblur",   (130, 206), "cont",    8, (1.00, 1.06)),   # the delivery carries on slower under the logo
]

# labels: (text, shot, start beat within the shot, end: None = shot end, or (last shot, None / beat))
LABELS = [
    ("PAPER FEED", "thread", 0, ("gears", None)),
    ("ROD FORMING", "garniture", 0, None),
    ("FILTER HOPPER", "hopper", 0, None),
    ("FILTER TIPPING", "rollers", 0, ("drums", None)),
    ("DRUM TRANSFER", "tipping", 0, None),
    ("CIGARETTE OUTPUT", "output", 0, None),
    ("CONVEYOR", "belt", 0, ("belt2", None)),
    ("MASS FLOW", "chute", 0, None),
    ("DELIVERY", "delivery", 0, None),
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
    src = "delivery" if name == "endblur" else name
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
        lead = (0.35 if s["tin"] == "open" else TDUR[s["tin"]] / FPS * 0.25) if s["tin"] in ("open", "stretch", "loupe") and b_in == 0 else 0.0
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
