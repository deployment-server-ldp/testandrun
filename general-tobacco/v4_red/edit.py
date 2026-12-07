"""General Tobacco Karachi — v4 RED (client revision of v4 "Blueprint").

Client notes: keep the WHOLE video (nothing trimmed, hands included), labels in the brand's red theme,
no dark transitions (the navy line-art is replaced by red ink on white).
The full source (0-42.4 s) plays in order; each segment is retimed by a few percent so every cut lands on a beat.
"""
FPS = 30
W, H = 1080, 1920
BPM = 110
BEAT = 60.0 / BPM
BAR = 4 * BEAT
RED = (0.80, 0.05, 0.09)
PAPER = (0.985, 0.975, 0.965)

# (beats, src_in, src_out, transition_in, cam) — segments are contiguous, covering 0.0-42.4 s of the source
_S = [
    (15, 0.00, 8.40, None,      dict(c=(0.5, 0.5), z=(1.04, 1.14), r=(-0.6, 0.4))),          # cut tobacco
    (6,  8.40, 11.50, "redline", dict(c=(0.5, 0.5), z=(1.04, 1.12), yaw=(0.0001, -0.00008))),  # bin + feeder
    (9,  11.50, 16.30, "scan",   dict(c=(0.5, 0.5), z=(1.04, 1.12), pitch=(0.00008, -0.00004))),  # machine hall
    (7,  16.30, 20.00, "slide",  dict(c=(0.5, 0.5), z=(1.04, 1.12), r=(0.5, -0.3))),           # maker
    (9,  20.00, 25.00, "redline", dict(c=(0.5, 0.5), z=(1.04, 1.12), yaw=(-0.0001, 0.0001))),  # tray
    (9,  25.00, 30.00, "sweep",  dict(c=(0.5, 0.5), z=(1.04, 1.13))),                         # tray filling
    (23, 30.00, 42.40, "redline", dict(c=(0.5, 0.5), z=(1.03, 1.12), pitch=(0.00006, -0.00004))),  # quality check
]
SHOTS = []
_b = 0
for i, (nb, s, e, tin, cam) in enumerate(_S):
    SHOTS.append(dict(i=i, b0=_b, t0=_b * BEAT, d=nb * BEAT, s=s, e=e, tin=tin, cam=cam))
    _b += nb
TOTAL_BEATS = _b          # 78
TOTAL = TOTAL_BEATS * BEAT

LABELS = [  # (beat_in, beat_out, text, target point)
    (7, 15, "CUT TOBACCO", (0.62, 0.36)),
    (15, 21, "TOBACCO FEED", (0.52, 0.50)),
    (21, 37, "CIGARETTE MAKING", (0.55, 0.42)),
    (37, 55, "TRAY FILLING", (0.50, 0.52)),
    (55, 68, "QUALITY CHECK", (0.50, 0.40)),
]
SECTION_BEATS = [15, 21, 37, 55]
TITLE_LOCK = 3 * BEAT
LOGO_IN = 68 * BEAT
LOGO_HIT = 70 * BEAT
