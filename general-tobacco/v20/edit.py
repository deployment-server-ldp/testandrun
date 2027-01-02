"""General Tobacco Karachi — v20 "HEX & HINGE" (cigarette making process — YouTube, landscape 1920x1080).

Source: 73.7 s, 1920x1088, ~49.3 fps, an already-cut montage of 43 shots in the client's order: the tray of
cigarettes, the packer's hopper, the packing hall with its operators, the pack-blank magazine, pack forming, pack
transfer, pack output, cellophane wrapping, pack collating, carton packing, finished cartons, the operators packing
cartons into cases by hand, case sealing, the warehouse. People kept (client's brief). Left out: a blurred pass of a
brown carton close to the lens inside the case packing. Converted to 30 fps by motion-compensated interpolation;
shots at real speed (only the last one slowed). Colours only corrected.

Pace: 128.57 BPM (14 frames a beat). Each process is a section of whole bars; shots inside cut on beats; every
process change is a 2-beat transition (0.93 s) that starts one beat before a downbeat so its centre lands on it.
"""
FPS = 30
W, H = 1920, 1080
BEAT_F = 14
BPM = 60.0 * FPS / BEAT_F
BEAT = BEAT_F / FPS
RED = (0.80, 0.05, 0.09)
PAPER = (0.99, 0.985, 0.975)
TDUR = {"open": 28, "hex": 28, "hinge": 28, "cut": 0, "cont": 0}

# frames available per shot (after the 30 fps conversion)
NF = {"s01": 76, "s02": 21, "s03": 49, "s04": 42, "s05": 56, "s06": 50, "s07": 50, "s08": 48, "s09": 50, "s10": 51,
      "s11": 47, "s12": 50, "s13": 49, "s14": 50, "s15": 52, "s16": 48, "s17": 47, "s18": 69, "s19": 56, "s20": 23,
      "s21": 49, "s22": 52, "s23": 48, "s24": 50, "s25": 51, "s26": 48, "s27": 50, "s28": 56, "s29": 41, "s30": 51,
      "s31": 89, "s32": 37, "s33": 20, "s34": 55, "s35": 48, "s36": 51, "s37": 49, "s38": 19, "s39": 48, "s40": 24,
      "s41": 25, "s42": 49, "s43": 47}

# processes: (label, transition in, shots)
SECTIONS = [
    ("CIGARETTE FEED", "open", ["s01"]),
    ("HOPPER FEED", "hex", ["s02", "s03", "s04", "s05", "s06", "s07"]),
    ("PACKING HALL", "hinge", ["s08", "s09", "s10"]),
    ("BLANK FEED", "hex", ["s11", "s12"]),
    ("PACK FORMING", "hinge", ["s13", "s14", "s15", "s16"]),
    ("PACK TRANSFER", "hex", ["s17", "s18", "s19", "s20"]),
    ("PACK OUTPUT", "hinge", ["s21", "s22"]),
    ("CELLO WRAPPING", "hex", ["s23", "s24", "s25", "s26"]),
    ("PACK COLLATING", "hinge", ["s27", "s28", "s29", "s30"]),
    ("CARTON PACKING", "hex", ["s31", "s32", "s33", "s34"]),
    ("FINISHED CARTONS", "hinge", ["s35"]),
    ("CASE PACKING", "hex", ["s36", "s37", "s38", "s39", "s40"]),
    ("CASE SEALING", "hinge", ["s41", "s42"]),
    ("WAREHOUSE", "hex", ["s43"]),
]
ZOOMS = [(1.00, 1.04), (1.04, 1.00)]
ANCHOR = {}
COUNTER = None


def _plan():
    """beats per shot: the nearest whole number of beats to the shot's real length, each section rounded to whole
    bars by giving / taking a beat where it changes the playback rate least (rates up to 1.2x: a slight speed change,
    never a trim of the process); the warehouse shot is stretched to one bar (slow motion) for its label."""
    out = []
    for si, (lab, tin, shots) in enumerate(SECTIONS):
        nxt_t = SECTIONS[si + 1][1] if si + 1 < len(SECTIONS) else "cont"
        tails = [TDUR[nxt_t] // 2 if k == len(shots) - 1 else 0 for k in range(len(shots))]
        avail = [(NF[s] - 1 - tl) / BEAT_F for s, tl in zip(shots, tails)]
        beats = [max(2, int(round(a))) for a in avail]
        if lab == "WAREHOUSE":
            out.append([4])
            continue
        best = None
        for target in sorted({max(4, int(sum(avail) // 4) * 4), max(4, int(sum(avail) // 4) * 4 + 4)}):
            bt = [max(2, int(round(a))) for a in avail]
            while sum(bt) > target and any(x > 2 for x in bt):
                j = max((i for i in range(len(bt)) if bt[i] > 2), key=lambda i: bt[i] / avail[i])
                bt[j] -= 1
            while sum(bt) < target:
                j = min(range(len(bt)), key=lambda i: (bt[i] + 1) / avail[i])
                bt[j] += 1
            if sum(bt) == target and max(avail[i] / bt[i] for i in range(len(bt))) <= 1.2:
                best = bt
                break
            best = bt
        out.append(best)
    return out


_S = []
for (lab, tin, shots), beats in zip(SECTIONS, _plan()):
    for k, (s, nb) in enumerate(zip(shots, beats)):
        _S.append((s, (0, NF[s]), tin if k == 0 else "cut", nb, ZOOMS[len(_S) % 2]))
_S.append(("endblur", (36, 47), "cont", 8, (1.04, 1.09)))   # the warehouse carries on very slow under the logo
_S[-2] = (_S[-2][0], (0, 36), _S[-2][2], _S[-2][3], _S[-2][4])

LABELS = [(lab, shots[0], 0, (shots[-1], None) if len(shots) > 1 else None) for lab, tin, shots in SECTIONS]

SHOTS = []
_b = 0.0
for i, (name, (f0, f1), tin, nb, zoom) in enumerate(_S):
    tail = TDUR[_S[i + 1][2]] if i + 1 < len(_S) else 0
    need = int(round(nb * BEAT * FPS)) + tail // 2 + 1
    n = f1 - f0
    speed = (n - 1) / need
    if name == "endblur" or speed < 0.97:
        speed = min(speed, 1.0)
    rate = 1.0
    if speed >= 0.97 and name != "endblur":
        rate = max(1.0, speed)                        # real speed, or a touch faster (<= 1.2x) to fit the bar
        speed = 1.0
    src = "s43" if name == "endblur" else name
    SHOTS.append(dict(i=i, name=name, src=src, f0=f0, f1=f1, n=n, b0=_b, t0=_b * BEAT, d=nb * BEAT, tin=tin,
                      zoom=zoom, speed=speed, rate=rate, need=need,
                      dir=("shots/" + name) if speed == 1.0 else ("slow/" + name)))
    _b += nb
TOTAL_BEATS = _b
TOTAL = TOTAL_BEATS * BEAT
BY = {s["name"]: s for s in SHOTS}

LOGO_IN = BY["endblur"]["t0"] + 0.5 * BEAT
LOGO_HIT = BY["endblur"]["t0"] + 1.0 * BEAT
LOGO_SUB = BY["endblur"]["t0"] + 3.0 * BEAT


def label_times():
    out = []
    for text, sname, b_in, b_out in LABELS:
        s = BY[sname]
        lead = (0.15 if s["tin"] == "open" else 0.05) if s["tin"] in ("open", "hex", "hinge") else 0.0
        t_in = s["t0"] + b_in * BEAT + lead
        if isinstance(b_out, tuple):
            e = BY[b_out[0]]
            t_end = e["t0"] + e["d"]
        else:
            t_end = s["t0"] + s["d"]
        out.append((text, t_in, t_end))
    return out


if __name__ == "__main__":
    for s in SHOTS:
        print(f"{s['name']:8s} n={s['n']:3d} beats={s['d'] / BEAT:4.1f} t0={s['t0']:6.2f} speed={s['speed']:.2f} rate={s['rate']:.2f} {s['tin']}")
    for l in label_times():
        print(f"  {l[0]:18s} {l[1]:6.2f} -> {l[2]:6.2f}  ({l[2] - l[1]:.2f}s)")
    print("TOTAL", TOTAL_BEATS, round(TOTAL, 2), "s; logo", round(LOGO_IN, 2), round(LOGO_HIT, 2), round(LOGO_SUB, 2))
