"""General Tobacco Karachi — v11 "FOLD & RULE" (Molins Mark 9.5 maker).

Source: 'Molins Mark 9.5 Cigarette Making Machine' (25.6 s, 720x1280, 30 fps, 12 shots, mostly gimbal moves):
cut tobacco, cigarettes, tipping drums, Molins badge, making hall, control panel, filter hopper, paper bobbin, tray
filler, tray, the full maker, filled trays pushed away; the source ends on its own defocus, kept for the logo.
Client: full reel, keep people, colours only corrected, fix the shake. Each shot is stabilised where that measurably
reduced jitter (prep.py + jerk check); smooth gimbal shots keep their original frames.
"""
FPS = 30
W, H = 1080, 1920
BPM = 105
BEAT = 60.0 / BPM
RED = (0.80, 0.05, 0.09)
PAPER = (0.99, 0.985, 0.975)
TDUR = {"open": 18, "fold": 16, "split": 12, "punch": 0, "cont": 0}

# (shot dir, frames available, transition in, label, camera (cx, cy, zoom) start -> end)
_S = [
    ("tobacco", 33,  "open",  "CUT TOBACCO",      ((0.5, 0.5, 1.00), (0.5, 0.5, 1.06))),
    ("cigs",    31,  "punch", "CIGARETTE MAKING", ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00))),
    ("drum",    49,  "punch", "CIGARETTE MAKING", ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05))),
    ("badge",   48,  "split", None,               ((0.5, 0.5, 1.05), (0.5, 0.5, 1.00))),
    ("hall",    77,  "fold",  "PRODUCTION FLOOR", ((0.5, 0.5, 1.00), (0.5, 0.5, 1.04))),
    ("panel",   36,  "split", None,               ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00))),
    ("hopper",  53,  "fold",  "FILTER FEED",      ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05))),
    ("bobbin",  59,  "split", "PAPER FEED",       ((0.5, 0.5, 1.05), (0.5, 0.5, 1.00))),
    ("filler",  103, "fold",  "TRAY FILLING",     ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05))),
    ("tray",    82,  "punch", "TRAY FILLING",     ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00))),
    ("wide",    90,  "split", "CIGARETTE MAKER",  ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05))),
    ("rack",    70,  "fold",  "READY TRAYS",      ((0.5, 0.5, 1.00), (0.5, 0.5, 1.03))),
    ("endblur", 88,  "cont",  None,               ((0.5, 0.5, 1.03), (0.5, 0.5, 1.08))),
]

SHOTS = []
_b = 0.0
Q = 0.25
for i, (name, n, tin, lab, cam) in enumerate(_S):
    tail = TDUR[_S[i + 1][2]] if i + 1 < len(_S) else 0
    if i + 1 < len(_S) and _S[i + 1][2] == "cont":
        nb = (n - 1) / FPS / BEAT                                    # continuous: exact length, no quantising
    else:
        nb = int(((n - tail - 1) / FPS) / (BEAT * Q)) * Q
    if i == len(_S) - 1:
        nb = (n - 2) / FPS / BEAT + 1.5                              # + a short hold on the last (defocused) frame
    SHOTS.append(dict(i=i, name=name, a=1, n=n, b0=_b, t0=_b * BEAT, d=nb * BEAT, tin=tin, label=lab, cam=cam))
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

LOGO_IN = SHOTS[-1]["t0"] + 0.3
LOGO_HIT = LOGO_IN + 2 * BEAT

if __name__ == "__main__":
    for s in SHOTS:
        print(f"{s['name']:8s} n={s['n']:4d} beats={s['d'] / BEAT:5.2f} t0={s['t0']:6.2f} {s['tin']:6s} {s['label']}")
    print("TOTAL", round(TOTAL_BEATS, 2), round(TOTAL, 2), "s; logo", round(LOGO_IN, 2), round(LOGO_HIT, 2))
