"""General Tobacco Karachi — v14 "DRUM & FLUTE" (Molins Mark 9.5 | high-speed cigarette making machine).

Source: 51.4 s, 720x1280, 30 fps, in the client's own order: walk round the maker, tobacco hopper and a tray of
tobacco poured in, cigarette-paper bobbin, paper path over the rollers, glue nozzles, rod knife and fluted drums,
operator loading filter rods, tipping-paper reel, tipping drums, cigarettes out, mass flow down the chute into the
tray filler, empty tray in, full trays out. The source's opening half-second whip, its dip to black at ~4 s, its
fade at ~48 s and its own end card are left out. People kept, colours only corrected.

Pace: 100 BPM = 18 frames a beat. Sections are whole bars; every transition is 2 beats (1.2 s) and starts one beat
before a downbeat so its centre lands on it. Short shots are slowed (motion-interpolated) to fill their beats.
"""
FPS = 30
W, H = 1080, 1920
BPM = 100.0
BEAT = 60.0 / BPM                      # 18 frames
RED = (0.80, 0.05, 0.09)
PAPER = (0.99, 0.985, 0.975)
TDUR = {"open": 36, "drum": 36, "flute": 36, "cut": 0, "cont": 0}

# (shot, source frame range used, transition in, beats, cam zoom start->end)
_S = [
    ("roll",      (0, 53), "open",  4, (1.00, 1.04)),
    ("roll2",     (0, 32), "cut",   2, (1.03, 1.00)),
    ("wide",      (0, 53), "cut",   2, (1.00, 1.04)),
    ("hopper",    (0, 43), "drum",  3, (1.00, 1.04)),
    ("pour",      (0, 43), "cut",   3, (1.04, 1.00)),
    ("tobacco",   (0, 44), "cut",   2, (1.00, 1.03)),
    ("bobbin",    (0, 42), "flute", 4, (1.00, 1.05)),
    ("cover",     (0, 40), "cut",   2, (1.03, 1.00)),
    ("rollers",   (0, 43), "cut",   3, (1.00, 1.03)),
    ("rollers2",  (0, 43), "cut",   3, (1.03, 1.00)),
    ("nozzles",   (0, 41), "drum",  4, (1.00, 1.04)),
    ("motor",     (0, 41), "cut",   2, (1.03, 1.00)),
    ("drums",     (0, 43), "cut",   2, (1.00, 1.03)),
    ("operator",  (0, 44), "flute", 3, (1.00, 1.03)),
    ("filters",   (0, 40), "cut",   2, (1.03, 1.00)),
    ("tipbobbin", (0, 40), "cut",   3, (1.00, 1.03)),
    ("tipping",   (0, 44), "drum",  3, (1.00, 1.04)),
    ("tipping2",  (0, 34), "cut",   2, (1.03, 1.00)),
    ("tipping3",  (0, 50), "cut",   3, (1.00, 1.03)),
    ("catcher",   (0, 44), "flute", 3, (1.00, 1.04)),
    ("chute",     (0, 41), "cut",   3, (1.03, 1.00)),
    ("output",    (0, 43), "cut",   2, (1.00, 1.03)),
    ("output2",   (0, 42), "drum",  2, (1.00, 1.03)),
    ("trayfill",  (0, 42), "cut",   2, (1.03, 1.00)),
    ("trayfill2", (0, 43), "cut",   2, (1.00, 1.03)),
    ("trayfill3", (0, 41), "cut",   2, (1.03, 1.00)),
    ("empty",     (0, 42), "flute", 3, (1.00, 1.04)),
    ("traymove",  (0, 42), "cut",   3, (1.03, 1.00)),
    ("full",      (0, 43), "cut",   2, (1.00, 1.03)),
    ("hands",     (0, 42), "drum",  3, (1.00, 1.04)),
    ("full2",     (0, 42), "cut",   3, (1.03, 1.00)),
    ("full3",     (0, 43), "cut",   2, (1.00, 1.03)),
    ("last",      (0, 38), "flute", 4, (1.00, 1.04)),
    ("endblur",   (31, 38), "cont", 8, (1.03, 1.08)),   # the last tray carries on very slow, defocused under the logo
]

# labels: (text, shot, start beat within the shot, end: None = shot end, or (last shot, None / beat))
LABELS = [
    ("MARK 9.5", "roll2", 0, ("wide", None)),
    ("TOBACCO FEED", "hopper", 0, ("tobacco", None)),
    ("PAPER BOBBIN", "bobbin", 0, None),
    ("PAPER FEED", "cover", 0, ("rollers2", None)),
    ("GLUING", "nozzles", 0, None),
    ("ROD CUTTING", "motor", 0, ("drums", None)),
    ("FILTER FEED", "operator", 0, ("filters", None)),
    ("TIPPING PAPER", "tipbobbin", 0, None),
    ("FILTER TIPPING", "tipping", 0, ("tipping3", None)),
    ("CIGARETTE OUTPUT", "catcher", 0, ("output", None)),
    ("TRAY FILLING", "output2", 0, ("trayfill3", None)),
    ("TRAY LOADING", "empty", 0, ("full", None)),
    ("FULL TRAYS", "hands", 0, ("full3", None)),
    ("HIGH SPEED", "last", 0, ("endblur", 0.75)),
]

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
    src = "last" if name == "endblur" else name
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
        lead = (0.3 if s["tin"] == "open" else TDUR[s["tin"]] / FPS * 0.5) if s["tin"] in ("open", "drum", "flute") and b_in == 0 else 0.0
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
