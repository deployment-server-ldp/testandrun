"""General Tobacco Karachi — v3 "AMBER CIRCUIT".

Source: hinge-lid packing line clip (48.5 s). Skipped: 0-3.1 (wide shot with people + tray loading
with operators), 34.4-36.4 (operator hands), the old white end card (46.3+). The CLASSIC blank feed
(36.5-37.9) is cropped so the operator at the right edge stays out of frame.

Look: teal/amber blockbuster grade (no fire/burn imagery), god-rays and flares, italic kinetic process labels (1-2 words),
3D extruded logo at the end. 100 BPM E-minor orchestral-hybrid score; every transition lands on a beat
and every section change on a bar downbeat with a musical hit. No whooshes.
"""
FPS = 30
W, H = 1080, 1920
BPM = 100
BEAT = 0.6
BAR = 2.4
AMBER = (1.0, 0.62, 0.18)

# (t0 in beats, src in, src out, transition-in, cam)
# cam: c=(cx,cy) source point held at centre, z zoom, r roll, yaw/pitch perspective.
_S = [
    (0,  3.20, 4.60, None,         dict(c=(0.5, 0.45), z=(1.35, 1.2), r=(1.5, 0.0))),          # intro bg (dark)
    (4,  3.20, 4.62, "light_wipe", dict(c=(0.5, 0.45), z=(1.08, 1.2), yaw=(0.0001, -0.00005))),
    (6,  4.75, 6.30, "cut",        dict(c=(0.5, 0.55), z=(1.2, 1.1), r=(-1.0, 0.5))),
    (8,  6.45, 8.10, "luma",       dict(c=(0.5, 0.5), z=(1.05, 1.22), pitch=(0.0001, -0.00005))),
    (12, 8.15, 9.75, "focus",       dict(c=(0.5, 0.5), z=(1.1, 1.22), r=(0.8, -0.6))),
    (14, 9.85, 11.45, "cut",       dict(c=(0.5, 0.5), z=(1.25, 1.12), yaw=(-0.0001, 0.0001))),
    (16, 11.50, 13.05, "spin",     dict(c=(0.5, 0.5), z=(1.08, 1.2))),
    (20, 13.10, 14.75, "diag",     dict(c=(0.5, 0.5), z=(1.1, 1.24), r=(-0.8, 0.8))),
    (22, 14.85, 16.40, "cut",      dict(c=(0.5, 0.5), z=(1.22, 1.3))),
    (23, 16.45, 18.05, "cut",      dict(c=(0.5, 0.5), z=(1.3, 1.2))),
    (24, 18.10, 19.75, "cut",      dict(c=(0.5, 0.5), z=(1.15, 1.25))),
    (25, 21.45, 23.05, "luma",     dict(c=(0.5, 0.5), z=(1.1, 1.22), pitch=(-0.0001, 0.00005))),
    (28, 28.10, 29.65, "light_wipe", dict(c=(0.5, 0.5), z=(1.1, 1.22), yaw=(0.0001, -0.0001))),
    (30, 29.75, 31.40, "cut",      dict(c=(0.5, 0.5), z=(1.2, 1.1), r=(1.0, -0.4))),
    (32, 31.50, 33.20, "spin",     dict(c=(0.5, 0.5), z=(1.08, 1.2))),
    (34, 33.27, 34.35, "cut",      dict(c=(0.5, 0.62), z=(1.25, 1.15))),
    (36, 36.50, 37.90, "focus",     dict(c=(0.36, 0.62), z=(1.55, 1.45), r=(0.6, -0.4))),
    (40, 38.40, 40.10, "diag",     dict(c=(0.5, 0.5), z=(1.08, 1.2), pitch=(0.0001, -0.00004))),
    (42, 40.30, 42.90, "cut",      dict(c=(0.5, 0.5), z=(1.2, 1.1), r=(-0.8, 0.4))),
    (44, 43.00, 46.20, "luma",     dict(c=(0.5, 0.5), z=(1.05, 1.25))),                        # outro
]
TOTAL_BEATS = 52  # 13 bars = 31.2 s
TOTAL = TOTAL_BEATS * BEAT

SHOTS = []
for i, (b0, s, e, tin, cam) in enumerate(_S):
    b1 = _S[i + 1][0] if i + 1 < len(_S) else TOTAL_BEATS
    SHOTS.append(dict(i=i, t0=b0 * BEAT, d=(b1 - b0) * BEAT, s=s, e=e, tin=tin, cam=cam,
                      intro=(i == 0), outro=(i == len(_S) - 1)))

# process labels (1-2 words), shown at the start of each section
LABELS = [
    (4, 12, "HOPPER FEED"),
    (12, 20, "GROUP FORMING"),
    (20, 28, "FOIL WRAPPING"),
    (28, 36, "PACK FORMING"),
    (36, 40, "BLANK FEED"),
    (40, 44, "PACK DISCHARGE"),
]
SECTION_BEATS = [4, 12, 20, 28, 36, 40, 44]
TITLE_LOCK = 2 * BEAT        # intro brand lock
LOGO_HIT = 48 * BEAT         # 3D logo lands on bar 12 downbeat (28.8 s)
