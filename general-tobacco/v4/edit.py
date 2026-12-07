"""General Tobacco Karachi — v4 "BLUEPRINT".

Source: tobacco -> cigarette making line clip (42.4 s). Gloved hands are in 0-8.3, 23.0-25.0 and 27.2-42.4,
so only these are used: 2.2-3.0 (tight upper-right crop of the tobacco, hand out of frame), 8.4-11.5 (tobacco bin
and feeder), 11.6-23.0 (making machines + tray), 25.1-27.1 (cigarettes filling the tray).

Look: clean bright natural grade, cyan blueprint graphics. Signature transition: footage turns into a glowing
technical line drawing (edge render) and resolves into the next shot. Labels decode from scrambled characters.
Music: 110 BPM Hijaz (D phrygian dominant) — plucked oud-like lines, darbuka/frame drum, drone, sub hits.
No whooshes: every transition is carried by the music.
"""
FPS = 30
W, H = 1080, 1920
BPM = 110
BEAT = 60.0 / BPM
BAR = 4 * BEAT
CYAN = (0.42, 0.86, 1.0)
NAVY = (0.015, 0.055, 0.11)

# (beat, src_in, src_out, transition_in, cam)
_S = [
    (0,  2.20, 3.00, None,       dict(c=(0.78, 0.22), z=(2.45, 2.35), r=(-1.0, 0.5))),    # intro: tobacco macro
    (8,  8.40, 8.98, "lineart",  dict(c=(0.5, 0.55), z=(1.1, 1.22), r=(1.0, -0.5))),     # bin
    (10, 9.02, 10.20, "cut",     dict(c=(0.5, 0.5), z=(1.2, 1.08), yaw=(0.0001, -0.0001))),
    (13, 10.25, 11.50, "scan",   dict(c=(0.5, 0.5), z=(1.08, 1.2), pitch=(0.0001, -0.00005))),
    (16, 11.60, 13.20, "lineart", dict(c=(0.5, 0.5), z=(1.05, 1.18), yaw=(-0.0001, 0.00008))),  # hall
    (19, 13.20, 14.80, "cut",    dict(c=(0.5, 0.5), z=(1.15, 1.08), r=(-0.6, 0.4))),
    (21, 14.80, 16.30, "slide",  dict(c=(0.5, 0.5), z=(1.08, 1.18))),
    (24, 16.30, 17.60, "cut",    dict(c=(0.5, 0.5), z=(1.2, 1.1), r=(0.8, -0.4))),
    (26, 17.60, 18.80, "cut",    dict(c=(0.5, 0.5), z=(1.1, 1.2), yaw=(0.0001, -0.0001))),
    (28, 18.80, 20.00, "scan",   dict(c=(0.5, 0.5), z=(1.08, 1.22), pitch=(0.0001, -0.00004))),
    (32, 20.00, 21.40, "lineart", dict(c=(0.5, 0.55), z=(1.1, 1.2), r=(-0.8, 0.4))),     # tray
    (35, 21.40, 22.90, "slide",  dict(c=(0.5, 0.5), z=(1.15, 1.08))),
    (38, 25.10, 27.10, "cut",    dict(c=(0.5, 0.42), z=(1.25, 1.42), pitch=(0.00008, -0.00004))),
    (44, 11.55, 13.10, "lineart", dict(c=(0.5, 0.5), z=(1.04, 1.2))),                    # outro
]
TOTAL_BEATS = 52
TOTAL = TOTAL_BEATS * BEAT

SHOTS = []
for i, (b0, s, e, tin, cam) in enumerate(_S):
    b1 = _S[i + 1][0] if i + 1 < len(_S) else TOTAL_BEATS
    SHOTS.append(dict(i=i, b0=b0, t0=b0 * BEAT, d=(b1 - b0) * BEAT, s=s, e=e, tin=tin, cam=cam,
                      intro=(i == 0), outro=(i == len(_S) - 1)))

LABELS = [
    (8, 16, "TOBACCO FEED", (0.52, 0.50)),
    (16, 32, "CIGARETTE MAKING", (0.55, 0.42)),
    (32, 44, "TRAY FILLING", (0.50, 0.52)),
]
SECTION_BEATS = [8, 16, 32, 44]
TITLE_LOCK = 4 * BEAT
LOGO_HIT = 48 * BEAT
