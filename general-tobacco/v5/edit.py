"""General Tobacco Karachi — v5 "WHITE CARD" (editorial gallery look).

Source: pack wrapping -> carton line -> case packing -> box taping (38.4 s, 29.97 fps).
Whole process kept (hands included, per client's last note); only the source's dark fade + a third-party end card
(35.75 s on); the box-taping shot is a 0.73x optical-flow slow-mo (frames_slow) are removed. Every segment is retimed a few percent so cuts land on beats.
"""
FPS = 30
SRC_FPS = 30000 / 1001
W, H = 1080, 1920
BPM = 100
BEAT = 60.0 / BPM
RED = (0.80, 0.05, 0.09)
PAPER = (0.99, 0.985, 0.975)

# (beats, src_in, src_out, transition_in, cam, label)
_S = [
    (6, 0.00, 3.78, None,    dict(c=((0.50, 0.50), (0.50, 0.50)), z=(1.00, 1.06)), None),
    (5, 3.84, 6.78, "card",  dict(c=((0.47, 0.50), (0.53, 0.50)), z=(1.04, 1.04)), "PACK FEED"),
    (6, 6.84, 10.42, "cut",  dict(c=((0.50, 0.50), (0.50, 0.50)), z=(1.06, 1.00)), "PACK GROUPING"),
    (6, 10.47, 13.79, "split", dict(c=((0.50, 0.47), (0.50, 0.53)), z=(1.04, 1.04)), "CARTON STACKING"),
    (6, 13.84, 17.26, "card", dict(c=((0.50, 0.50), (0.50, 0.50)), z=(1.00, 1.06)), "CARTON SEALING"),
    (7, 17.31, 21.30, "zoom", dict(c=((0.53, 0.50), (0.47, 0.50)), z=(1.04, 1.04)), "CARTON OUTFEED"),
    (9, 21.35, 26.70, "split", dict(c=((0.50, 0.50), (0.50, 0.50)), z=(1.05, 1.00)), "COLLECTION"),
    (11, 26.76, 33.07, "card", dict(c=((0.50, 0.50), (0.50, 0.50)), z=(1.00, 1.05)), "CASE PACKING"),
    (6, 0.0, 3.60, "cut",  dict(c=((0.50, 0.50), (0.50, 0.50)), z=(1.00, 1.04), slow=True), "BOX SEALING"),  # 33.13-35.75 optical-flow slow-mo
]
SHOTS = []
_b = 0
for i, (nb, s, e, tin, cam, lab) in enumerate(_S):
    SHOTS.append(dict(i=i, b0=_b, t0=_b * BEAT, d=nb * BEAT, s=s, e=e, tin=tin, cam=cam, label=lab))
    _b += nb
TOTAL_BEATS = _b          # 62
TOTAL = TOTAL_BEATS * BEAT

TITLE_IN, TITLE_LOCK, TITLE_OUT = 0.2, 2 * BEAT, 5.2 * BEAT
LOGO_IN = SHOTS[-1]["t0"] + 1 * BEAT    # beat 57
LOGO_HIT = LOGO_IN + 1 * BEAT           # beat 58
