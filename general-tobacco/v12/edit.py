"""General Tobacco Karachi — v12 "SLAT & LENS" (Mark 9 cigarette making machine, 5,000 cigarettes per minute).

Source: 53.1 s, 720x1280, 30 fps, 20 shots in the client's own order: cigarettes leaving the maker, tobacco poured
into the case tipper, tipper, floor, drum, HMI, one long move over the maker (paper web, then filter snake),
cabinet, belt, one long move over the filter-tipping drums, catcher, finished cigarettes, tray filler, unloader,
tray, loading, tray handled, tray close-up, rack pushed, rack. The source's own orange light-leak (~32 s) and
its fade to black are left out. Every shot is kept (full reel), people kept, colours only corrected.

Pace (client feedback on v11: slower, transitions not too quick, captions readable): 120 BPM, 15 frames a beat.
Segments between transitions are whole bars; each transition is 2 beats (1 s) and starts 1 beat before a downbeat,
so its centre lands on the downbeat. Short shots are slowed (motion-interpolated) to hold at least 1 beat.
"""
FPS = 30
W, H = 1080, 1920
BPM = 120
BEAT = 60.0 / BPM                      # 15 frames
RED = (0.80, 0.05, 0.09)
PAPER = (0.99, 0.985, 0.975)
TDUR = {"open": 30, "slats": 30, "lens": 30, "cut": 0, "cont": 0}

# (shot, source frame range used (start, end excl, 0-based in shots/<name>), transition in, beats, cam zoom start->end)
_S = [
    ("output",    (0, 48),   "open",  6, (1.00, 1.05)),
    ("pour",      (0, 61),   "cut",   3, (1.04, 1.00)),
    ("tipper",    (0, 42),   "cut",   3, (1.00, 1.05)),
    ("hall",      (0, 79),   "slats", 5, (1.00, 1.04)),
    ("drum",      (0, 24),   "cut",   3, (1.04, 1.00)),
    ("hmi",       (0, 66),   "cut",   4, (1.00, 1.04)),
    ("maker",     (0, 244),  "lens",  16, (1.00, 1.03)),
    ("cabinet",   (0, 39),   "cut",   3, (1.04, 1.00)),
    ("belt",      (0, 25),   "cut",   1, (1.00, 1.03)),
    ("tipping",   (0, 327),  "slats", 20, (1.00, 1.03)),
    ("catcher",   (0, 78),   "lens",  5, (1.00, 1.04)),
    ("cigs",      (0, 56),   "cut",   6, (1.04, 1.00)),
    ("trayfill",  (0, 64),   "cut",   5, (1.00, 1.04)),
    ("unloader",  (0, 34),   "slats", 2, (1.03, 1.00)),
    ("tray",      (0, 64),   "cut",   4, (1.00, 1.04)),
    ("loading",   (0, 53),   "cut",   2, (1.03, 1.00)),
    ("mantray",   (0, 74),   "lens",  4, (1.00, 1.04)),
    ("trayclose", (0, 39),   "cut",   2, (1.04, 1.00)),
    ("push",      (0, 45),   "cut",   2, (1.00, 1.03)),
    ("rack",      (0, 55),   "slats", 8, (1.00, 1.03)),
    ("endblur",   (50, 55),  "cont",  8, (1.03, 1.08)),   # rack's last frames, very slow, defocused under the logo
]

# labels: (text, shot, start beat within the shot, end beat within the shot or None = to the shot group's end)
LABELS = [
    ("CIGARETTE MAKING", "output", 0, None),
    ("TOBACCO FEED", "pour", 0, ("tipper", None)),
    ("PRODUCTION FLOOR", "hall", 0, None),
    ("CONTROL PANEL", "hmi", 0, None),
    ("PAPER FEED", "maker", 0, 8),
    ("FILTER FEED", "maker", 8, None),
    ("FILTER TIPPING", "tipping", 0, 11),
    ("CIGARETTE OUTPUT", "catcher", 0, None),
    ("TRAY FILLING", "trayfill", 0, None),
    ("TRAY LOADING", "tray", 0, ("loading", None)),
    ("TRAY HANDLING", "mantray", 0, ("push", None)),
    ("READY TRAYS", "rack", 0, None),
]
COUNTER = ("cigs", 5000, "/ MIN")          # kinetic count-up on the finished-cigarettes shot (client: 5,000 per minute)

SHOTS = []
_b = 0.0
for i, (name, (f0, f1), tin, nb, zoom) in enumerate(_S):
    tail = TDUR[_S[i + 1][2]] if i + 1 < len(_S) else 0
    need = int(round(nb * BEAT * FPS)) + tail + 1
    n = f1 - f0
    if name == "endblur":
        speed = 0.12
    else:
        speed = min(1.0, (n - 1) / need)
        if speed > 0.97:
            speed = 1.0
    src = "rack" if name == "endblur" else name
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
        lead = TDUR[s["tin"]] / FPS * 0.6 if s["tin"] in ("open", "slats", "lens") and b_in == 0 else 0.12
        t_in = s["t0"] + b_in * BEAT + lead
        if isinstance(b_out, tuple):
            e = BY[b_out[0]]
            t_end = e["t0"] + e["d"]
        elif b_out is None:
            t_end = s["t0"] + s["d"]
        else:
            t_end = s["t0"] + b_out * BEAT
        out.append((text, t_in, t_end - 0.06))
    return out


if __name__ == "__main__":
    for s in SHOTS:
        print(f"{s['name']:9s} n={s['n']:4d} beats={s['d'] / BEAT:5.1f} t0={s['t0']:6.2f} speed={s['speed']:.2f} {s['tin']}")
    for l in label_times():
        print(f"  {l[0]:18s} {l[1]:6.2f} -> {l[2]:6.2f}  ({l[2] - l[1]:.2f}s)")
    print("TOTAL", TOTAL_BEATS, round(TOTAL, 2), "s; logo", round(LOGO_IN, 2), round(LOGO_HIT, 2), round(LOGO_SUB, 2))
