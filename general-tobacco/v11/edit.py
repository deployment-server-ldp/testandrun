"""General Tobacco Karachi — v11 "FOLD & RULE" (rev 2: slower, bar-aligned) (Molins Mark 9.5 maker).

Source: 'Molins Mark 9.5 Cigarette Making Machine' (25.6 s, 720x1280, 30 fps, 12 shots, mostly gimbal moves):
cut tobacco, cigarettes, tipping drums, Molins badge, making hall, control panel, filter hopper, paper bobbin, tray
filler, tray, the full maker, filled trays pushed away; the source ends on its own defocus, kept for the logo.
Client: full reel, keep people, colours only corrected, fix the shake. Each shot is stabilised where that measurably
reduced jitter (prep.py + jerk check); smooth gimbal shots keep their original frames.
"""
FPS = 30
W, H = 1080, 1920
BPM = 90                                   # 20 frames per beat
BEAT = 60.0 / BPM
RED = (0.80, 0.05, 0.09)
PAPER = (0.99, 0.985, 0.975)
TDUR = {"open": 40, "fold": 40, "split": 40, "cut": 0, "cont": 0}   # 2-beat transitions, centred on a downbeat

# (shot dir, source frames, transition in, label, beats on screen, camera (cx, cy, zoom) start -> end)
# Segments between transitions are whole bars; each transition starts 1 beat before a downbeat so the page / slice
# passes the centre exactly on the downbeat. Shots are slowed (motion-interpolated, slow.py) to fill their beats.
_S = [
    ("tobacco", 33,  "open",  "CUT TOBACCO",      4, ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05))),
    ("cigs",    31,  "cut",   "CIGARETTE MAKING", 2, ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00))),
    ("drum",    49,  "cut",   "CIGARETTE MAKING", 3, ((0.5, 0.5, 1.00), (0.5, 0.5, 1.04))),
    ("badge",   48,  "cut",   None,               3, ((0.5, 0.5, 1.04), (0.5, 0.5, 1.00))),
    ("hall",    77,  "fold",  "PRODUCTION FLOOR", 6, ((0.5, 0.5, 1.00), (0.5, 0.5, 1.04))),
    ("panel",   36,  "cut",   None,               2, ((0.5, 0.5, 1.03), (0.5, 0.5, 1.00))),
    ("hopper",  53,  "split", "FILTER FEED",      4, ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05))),
    ("bobbin",  59,  "fold",  "PAPER FEED",       4, ((0.5, 0.5, 1.05), (0.5, 0.5, 1.00))),
    ("filler",  103, "split", "TRAY FILLING",     5, ((0.5, 0.5, 1.00), (0.5, 0.5, 1.04))),
    ("tray",    82,  "cut",   "TRAY FILLING",     3, ((0.5, 0.5, 1.03), (0.5, 0.5, 1.00))),
    ("wide",    90,  "fold",  "CIGARETTE MAKER",  4, ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05))),
    ("rack",    70,  "split", "READY TRAYS",      4, ((0.5, 0.5, 1.00), (0.5, 0.5, 1.03))),
    ("endblur", 88,  "cont",  None,               7, ((0.5, 0.5, 1.03), (0.5, 0.5, 1.08))),
]

SHOTS = []
_b = 0.0
for i, (name, n, tin, lab, nb, cam) in enumerate(_S):
    tail = TDUR[_S[i + 1][2]] if i + 1 < len(_S) else 0
    need = int(nb * BEAT * FPS) + tail + 2                       # frames this shot must supply
    speed = 1.0 if name == "endblur" else min(1.0, (n - 1) / need)
    if speed > 0.97:
        speed = 1.0
    SHOTS.append(dict(i=i, name=name, a=1, n=n, b0=_b, t0=_b * BEAT, d=nb * BEAT, tin=tin, label=lab, cam=cam,
                      speed=speed, need=need, dir=("shots/" if speed == 1.0 else "slow/") + name))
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

LOGO_IN = SHOTS[-1]["t0"] + 0.6 * BEAT        # GENERAL | TOBACCO open on the downbeat after it
LOGO_HIT = SHOTS[-1]["t0"] + 3 * BEAT         # KARACHI

if __name__ == "__main__":
    for s in SHOTS:
        print(f"{s['name']:8s} n={s['n']:4d} beats={s['d'] / BEAT:4.1f} t0={s['t0']:6.2f} speed={s['speed']:.2f} {s['tin']:6s} {s['label']}")
    print("TOTAL", round(TOTAL_BEATS, 2), round(TOTAL, 2), "s; logo", round(LOGO_IN, 2), round(LOGO_HIT, 2))
