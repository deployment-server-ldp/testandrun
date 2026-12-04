"""General Tobacco Karachi — v2 "SILVER LINE".

Source: cigarette-pack wrapping machine clip (14 s, 720x1280). Humans appear 3.9-11.0 s:
only 0.0-3.9 (wrapping head), 3.95-4.9 lower-left crop (pusher, operator out of frame)
and 11.0-13.95 (pack conveyor) are used.

Look: silver monochrome world, product packs keep their red (selective colour),
champagne-gold Swiss grid graphics, serif brand typography, 90 BPM piano/strings score.
Transitions: grid-cell reveal, venetian slats, iris, push, triptych, light dissolve.
No whooshes (client preference).
"""
FPS = 30
W, H = 1080, 1920
BPM = 90
BEAT = 60.0 / BPM          # 0.6667 s
BAR = 4 * BEAT             # 2.6667 s

GOLD = (0.86, 0.74, 0.50)

# cam: c=(cx, cy) source point (0-1) held at frame centre, z zoom over the shot,
#      r roll deg, yaw/pitch perspective (2.5D parallax swing). speed = src s per out s.
SHOTS = [
    # intro grid draws on black, cells open onto the wrapping head
    dict(name="open",  t0=0.0,        d=BAR,        s=0.10, e=1.45, tin=None,
         cam=dict(c=(0.42, 0.55), z=(1.55, 1.38), r=(-1.0, 0.0), yaw=(0.0001, -0.00005))),
    dict(name="head",  t0=BAR,        d=2 * BEAT,   s=1.50, e=2.85, tin="slats_v",
         cam=dict(c=(0.50, 0.50), z=(1.06, 1.16), pitch=(0.00008, -0.00004))),
    dict(name="tri",   t0=BAR + 2 * BEAT, d=BAR + 2 * BEAT, s=0.0, e=0.0, tin="triptych", cam={}),
    dict(name="push",  t0=2 * BAR + 4 * BEAT, d=2 * BEAT, s=3.95, e=4.85, tin="iris",
         cam=dict(c=(0.40, 0.66), z=(1.55, 1.45), r=(0.8, -0.4))),
    dict(name="detail", t0=2 * BAR + 6 * BEAT, d=2 * BEAT, s=2.85, e=3.85, tin="slats_h",
         cam=dict(c=(0.30, 0.47), z=(1.5, 1.62), yaw=(-0.0001, 0.0001))),
    dict(name="packs", t0=4 * BAR, d=BAR, s=11.0, e=12.35, tin="push_up", freeze=(2 * BEAT, 0.4),
         cam=dict(c=(0.48, 0.52), z=(1.12, 1.30), r=(-0.8, 0.6), pitch=(0.0001, -0.00005))),
    dict(name="macro", t0=5 * BAR, d=BAR, s=12.30, e=13.90, tin="iris_gold",
         cam=dict(c=(0.55, 0.58), z=(1.55, 1.42), yaw=(0.00012, -0.00006))),
    dict(name="outro", t0=6 * BAR, d=2 * BAR, s=11.05, e=13.90, tin="dissolve", outro=True,
         cam=dict(c=(0.5, 0.5), z=(1.04, 1.24), pitch=(0.00006, -0.00004))),
]
TOTAL = 8 * BAR  # 21.33 s

# triptych panels: (src_s, src_e, cam)
TRI = [
    (0.4, 1.9, dict(c=(0.62, 0.30), z=(1.45, 1.55))),
    (11.2, 12.6, dict(c=(0.50, 0.55), z=(1.25, 1.35))),
    (4.0, 4.85, dict(c=(0.42, 0.70), z=(1.55, 1.45))),
]
BRAND_IN = BAR + 2 * BEAT + 0.55     # brand title starts during the triptych
BRAND_HIT = BAR + 4 * BEAT            # impact when it settles (on the downbeat)
FREEZE_HIT = 4 * BAR + 2 * BEAT
OUTRO_HIT = 6 * BAR + BAR + 0 * BEAT  # logo lock on the last bar's downbeat
