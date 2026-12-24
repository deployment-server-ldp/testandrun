"""General Tobacco Karachi — v15 "GLASS & GRID" (5,500 cig. per minute | Mark 9.5 making machine with Max 70).

Source: 22.8 s, 720x1280, 30 fps, in the client's own order: tipped cigarettes on the Max 70 drum, the production
hall, the control panel, rod detail, transfer wheel, filter hopper and drums, the tray filler, cigarettes in mass
flow, an empty tray, tray filling, the full tray moved out. People removed (client's brief): the operator shot and the
glass-door chute shot (a person reflected in the glass all through it) are left out. Colours only corrected.

Pace: 90 BPM = 20 frames a beat. Sections are whole bars; every transition is 2 beats (1.33 s) and starts one beat
before a downbeat so its centre lands on it. Short shots are slowed (motion-interpolated) to fill their beats; the
outgoing shot of a transition holds its last frame for the second half.
"""
FPS = 30
W, H = 1080, 1920
BPM = 90.0
BEAT = 60.0 / BPM                      # 20 frames
RED = (0.80, 0.05, 0.09)
PAPER = (0.99, 0.985, 0.975)
TDUR = {"open": 40, "grid": 40, "glass": 40, "cut": 0, "cont": 0}

# (shot, source frame range used, transition in, beats, cam zoom start->end)
_S = [
    ("cigs",     (0, 37),  "open",  4, (1.00, 1.05)),
    ("hall",     (0, 60),  "cut",   4, (1.04, 1.00)),
    ("panel",    (0, 59),  "grid",  4, (1.00, 1.04)),
    ("detail",   (0, 35),  "cut",   2, (1.03, 1.00)),
    ("wheel",    (0, 36),  "cut",   2, (1.00, 1.03)),
    ("drums",    (0, 30),  "glass", 4, (1.00, 1.04)),
    ("unloader", (0, 30),  "cut",   2, (1.03, 1.00)),
    ("line",     (0, 29),  "cut",   2, (1.00, 1.03)),
    ("mass",     (0, 28),  "grid",  3, (1.30, 1.34)),   # framed low: a blurred figure behind the glass at the top
    ("empty",    (0, 34),  "cut",   2, (1.03, 1.00)),
    ("trayfill", (0, 100), "cut",   3, (1.00, 1.03)),
    ("traymove", (0, 74),  "glass", 4, (1.00, 1.04)),   # ends where the end background picks up (74)
    ("endblur",  (74, 82), "cont",  8, (1.03, 1.08)),   # the full tray carries on very slow, defocused under the logo
]

# labels: (text, shot, start beat within the shot, end: None = shot end, or (last shot, None / beat))
LABELS = [
    ("FILTER TIPPING", "cigs", 0, None),
    ("MAKING LINE", "hall", 0, None),
    ("CONTROL PANEL", "panel", 0, None),
    ("ROD MAKING", "detail", 0, ("wheel", None)),
    ("FILTER FEED", "drums", 0, None),
    ("TRAY FILLER", "unloader", 0, ("line", None)),
    ("TRAY FILLING", "empty", 0, ("trayfill", None)),
    ("FULL TRAY", "traymove", 0, ("endblur", 0.75)),
]
ANCHOR = {"mass": 1.0}                 # vertical crop anchor (0 top, 0.5 centre, 1 bottom)
COUNTER = ("mass", 5500)               # 0 -> 5,500 CIGARETTES / MIN over the mass-flow shot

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
    src = "traymove" if name == "endblur" else name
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
        lead = (0.3 if s["tin"] == "open" else TDUR[s["tin"]] / FPS * 0.25) if s["tin"] in ("open", "grid", "glass") and b_in == 0 else 0.0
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
