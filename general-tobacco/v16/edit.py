"""General Tobacco Karachi — v16 "FOCUS & STACK" (8,000 cigarettes per minute | Protos 80 ER making machine).

Source: 27.4 s, 720x1280, 30 fps, in the client's own order: cigarettes in the catcher, tipped cigarettes on the
belt, the maker's feed window, paper-reel holders, control buttons and touch screens, the maker with a tray on top,
filter hopper, transfer drum, cigarettes along the side, tipped cigarettes close up, tray filler, tray filling, the
hall. People removed (client's brief): the operator lifting a tray, the man carrying a tray and his hands (with the
source's dissolve to him), plus its orange light-leak flash and fade to black; the filter-hopper shot is framed high
to lose a gloved hand at its bottom. Colours only corrected.

Pace: 90 BPM edit grid (20 frames a beat; the score runs double-time at 180). Sections are whole bars; every
transition is 2 beats (1.33 s) and starts one beat before a downbeat so its centre lands on it.
"""
FPS = 30
W, H = 1080, 1920
BPM = 90.0
BEAT = 60.0 / BPM                      # 20 frames
RED = (0.80, 0.05, 0.09)
PAPER = (0.99, 0.985, 0.975)
TDUR = {"open": 40, "stack": 40, "focus": 40, "cut": 0, "cont": 0}

# (shot, source frame range used, transition in, beats, cam zoom start->end)
_S = [
    ("catcher",  (0, 23),  "open",  2, (1.00, 1.04)),
    ("tipped",   (0, 22),  "cut",   2, (1.03, 1.00)),
    ("front",    (0, 29),  "cut",   3, (1.00, 1.04)),
    ("yellow",   (0, 28),  "cut",   3, (1.04, 1.00)),
    ("close",    (0, 30),  "cut",   2, (1.00, 1.03)),
    ("buttons",  (0, 28),  "stack", 3, (1.00, 1.04)),
    ("screen",   (0, 27),  "cut",   3, (1.03, 1.00)),
    ("screen2",  (0, 30),  "cut",   2, (1.00, 1.03)),
    ("maker",    (0, 56),  "focus", 4, (1.00, 1.04)),
    ("filters",  (0, 29),  "cut",   3, (1.30, 1.34)),   # framed high: a gloved hand at the bottom of the source
    ("drum",     (0, 48),  "cut",   3, (1.03, 1.00)),
    ("rodside",  (0, 57),  "cut",   2, (1.00, 1.03)),
    ("cigs2",    (0, 30),  "stack", 3, (1.00, 1.04)),
    ("panel2",   (0, 28),  "cut",   3, (1.04, 1.00)),
    ("trayfill", (0, 29),  "cut",   3, (1.00, 1.03)),
    ("tray",     (0, 30),  "cut",   3, (1.03, 1.00)),
    ("hall",     (0, 62),  "focus", 4, (1.00, 1.04)),
    ("endblur",  (62, 69), "cont",  8, (1.04, 1.09)),   # the hall carries on very slow, defocused under the logo
]

# labels: (text, shot, start beat within the shot, end: None = shot end, or (last shot, None / beat))
LABELS = [
    ("FILTER TIPPING", "catcher", 0, ("tipped", None)),
    ("TOBACCO FEED", "front", 0, None),
    ("PAPER REELS", "yellow", 0, ("close", None)),
    ("CONTROL PANEL", "buttons", 0, ("screen2", None)),
    ("PROTOS 80 ER", "maker", 0, None),
    ("FILTER FEED", "filters", 0, None),
    ("CIGARETTE TRANSFER", "drum", 0, ("rodside", None)),
    ("MASS FLOW", "panel2", 0, None),
    ("TRAY FILLING", "trayfill", 0, ("tray", None)),
]
ANCHOR = {"filters": 0.0}              # vertical crop anchor (0 top, 0.5 centre, 1 bottom)
COUNTER = ("cigs2", 8000)              # 0 -> 8,000 CIGARETTES / MIN over the tipped cigarettes close up

SHOTS = []
_b = 0.0
for i, (name, (f0, f1), tin, nb, zoom) in enumerate(_S):
    tail = TDUR[_S[i + 1][2]] if i + 1 < len(_S) else 0
    need = int(round(nb * BEAT * FPS)) + tail // 2 + 1     # the outgoing shot holds its last frame for the 2nd half
    n = f1 - f0
    if name == "endblur":
        speed = 0.15
    else:
        speed = min(1.0, (n - 1) / need)
        if speed > 0.97:
            speed = 1.0
    src = "hall" if name == "endblur" else name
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
        lead = (0.3 if s["tin"] == "open" else TDUR[s["tin"]] / FPS * 0.25) if s["tin"] in ("open", "stack", "focus") and b_in == 0 else 0.0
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
