"""General Tobacco Karachi — v13 "TEAR TAPE" (OEM cigarette manufacturing for private label brands: packing line).

Source: 36.8 s, 720x1280, 30 fps, packing line in the client's own order: packer hopper, blank feed, foil/inner
liner reel, pack forming, folding turret, packs out, cello film reels, wrapping (star wheel, guide, wrapped packs on
the belt), cartoner infeed, cartoner, carton forming, cartons, transfer belts, carton sealing, cartons out, hands
checking a carton, case packing, finished cartons, stacked cases. The source's opening white flash, the flash +
fade to black at ~32.5 s and its own end card are left out. Every shot is kept, people kept, colours only corrected.

Pace: 112.5 BPM = 16 frames a beat. Sections are whole bars; every transition is 2 beats (1.07 s) and starts one beat
before a downbeat so its centre lands on it. Short shots are slowed (motion-interpolated) to fill their beats.
"""
FPS = 30
W, H = 1080, 1920
BPM = 112.5
BEAT = 60.0 / BPM                      # 16 frames
RED = (0.80, 0.05, 0.09)
PAPER = (0.99, 0.985, 0.975)
TDUR = {"open": 32, "tear": 32, "push": 32, "cut": 0, "cont": 0}

# (shot, source frame range used, transition in, beats, cam zoom start->end)
_S = [
    ("hopper",   (0, 92), "open", 4, (1.00, 1.05)),
    ("blank",    (0, 57), "cut",  4, (1.04, 1.00)),
    ("foil",     (0, 32), "cut",  4, (1.00, 1.04)),
    ("former",   (0, 55), "tear", 5, (1.00, 1.04)),
    ("turret",   (0, 33), "cut",  3, (1.04, 1.00)),
    ("packout",  (0, 43), "cut",  4, (1.00, 1.04)),
    ("cello",    (0, 43), "push", 5, (1.00, 1.04)),
    ("star",     (0, 33), "cut",  2, (1.03, 1.00)),
    ("guide",    (0, 28), "cut",  3, (1.00, 1.03)),
    ("wrapped",  (0, 32), "cut",  2, (1.03, 1.00)),
    ("cartoner", (0, 33), "tear", 4, (1.00, 1.04)),
    ("cinside",  (0, 33), "cut",  2, (1.03, 1.00)),
    ("carton",   (0, 32), "cut",  3, (1.00, 1.03)),
    ("cartons",  (0, 44), "cut",  3, (1.03, 1.00)),
    ("cartons2", (0, 32), "push", 3, (1.00, 1.04)),
    ("belts",    (0, 33), "cut",  3, (1.04, 1.00)),
    ("sealer",   (0, 51), "cut",  3, (1.00, 1.03)),    # the source's own dip to black (its frames 52-65) is cut out
    ("sealer2",  (0, 29), "cut",  3, (1.03, 1.00)),
    ("cout",     (0, 50), "cut",  4, (1.04, 1.00)),
    ("check",    (0, 34), "tear", 5, (1.00, 1.04)),
    ("case",     (0, 90), "cut",  7, (1.03, 1.00)),
    ("stock",    (0, 28), "push", 4, (1.00, 1.04)),
    ("endblur",  (0, 9),  "cont", 8, (1.03, 1.08)),    # the stacked cases, very slow, defocused under the logo
]

# labels: (text, shot, start beat within the shot, end: None = shot end, or (last shot, None))
LABELS = [
    ("CIGARETTE FEED", "hopper", 0, None),
    ("BLANK FEED", "blank", 0, None),
    ("FOIL FEED", "foil", 0, None),
    ("PACK FORMING", "former", 0, ("turret", None)),
    ("PACK OUTPUT", "packout", 0, None),
    ("CELLO FILM", "cello", 0, None),
    ("CELLO WRAPPING", "star", 0, ("wrapped", None)),
    ("CARTONING", "cartoner", 0, ("cinside", None)),
    ("CARTON FORMING", "carton", 0, ("cartons", None)),
    ("CARTON TRANSFER", "cartons2", 0, ("belts", None)),
    ("CARTON SEALING", "sealer", 0, ("sealer2", None)),
    ("CARTON OUTPUT", "cout", 0, None),
    ("QUALITY CHECK", "check", 0, None),
    ("CASE PACKING", "case", 0, None),
    ("PRIVATE LABEL", "stock", 0, ("endblur", 0.75)),
]

SHOTS = []
_b = 0.0
for i, (name, (f0, f1), tin, nb, zoom) in enumerate(_S):
    tail = TDUR[_S[i + 1][2]] if i + 1 < len(_S) else 0
    need = int(round(nb * BEAT * FPS)) + tail + 1
    n = f1 - f0
    if name == "endblur":
        speed = 0.15
    else:
        speed = min(1.0, (n - 1) / need)
        if speed > 0.97:
            speed = 1.0
    src = "cases" if name == "endblur" else name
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
        lead = (0.3 if s["tin"] == "open" else TDUR[s["tin"]] / FPS * 0.6) if s["tin"] in ("open", "tear", "push") and b_in == 0 else 0.12
        t_in = s["t0"] + b_in * BEAT + lead
        if isinstance(b_out, tuple):
            e = BY[b_out[0]]
            t_end = e["t0"] + (e["d"] if b_out[1] is None else b_out[1] * BEAT)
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
