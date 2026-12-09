"""General Tobacco Karachi — v6 "LAUNCH" (HLP 250 hinge-lid packer, product-launch look).

Source HLP-250.MOV (22.4 s, 1080x1920) is itself an edited reel with baked-in glitch / neon / black transitions and
people on the floor. Only clean, people-free machine footage is used (frame ranges below, transition frames excluded);
the wide line shot is dropped (operators at the machines); two shots are reframed to keep operators out; the end logo sits on a hero still of the finished packs. Each shot is slowed with optical-flow interpolation (prep.py) and
re-ordered to follow the packing process.
"""
FPS = 30
W, H = 1080, 1920
BPM = 120
BEAT = 60.0 / BPM
RED = (0.80, 0.05, 0.09)
PAPER = (0.99, 0.985, 0.975)

# (name, src_first, src_last, beats, crop (cx, cy, zoom) start->end, transition_in, label)
_S = [
    ("reels",   454, 484, 6, ((0.50, 0.50, 1.00), (0.50, 0.50, 1.06)), None,     None),        # HLP 250 front: title shot
    ("hopper",  260, 286, 4, ((0.50, 0.50, 1.08), (0.50, 0.46, 1.00)), "type",   "HOPPER"),
    ("rotary",  294, 315, 4, ((0.50, 0.50, 1.00), (0.50, 0.50, 1.07)), "slice",  "COLLATION"),
    ("bobbin",  384, 430, 5, ((0.60, 0.42, 1.22), (0.60, 0.46, 1.16)), "glass",  "FOIL FEED"),
    ("blank",   141, 164, 4, ((0.60, 0.62, 1.30), (0.60, 0.60, 1.24)), "type",   "BLANK FEED"),
    ("rollers", 203, 218, 3, ((0.52, 0.55, 1.10), (0.52, 0.55, 1.04)), "cut",    "PACK FORMING"),
    ("folding", 178, 193, 3, ((0.50, 0.50, 1.00), (0.50, 0.50, 1.06)), "slice",  "FOLDING"),
    ("drive",   489, 494, 1, ((0.50, 0.50, 1.04), (0.50, 0.50, 1.08)), "cut",    "DISCHARGE"),
    ("packs",   497, 502, 2, ((0.50, 0.55, 1.10), (0.50, 0.55, 1.04)), "cut",    "DISCHARGE"),
    ("hold",    502, 502, 8, ((0.50, 0.56, 1.04), (0.50, 0.53, 1.13)), "freeze", None),   # hero still of the packs
]
SHOTS = []
_b = 0
for i, (name, f0, f1, nb, crop, tin, lab) in enumerate(_S):
    SHOTS.append(dict(i=i, name=name, f0=f0, f1=f1, b0=_b, t0=_b * BEAT, d=nb * BEAT, nf=int(round(nb * BEAT * FPS)),
                      crop=crop, tin=tin, label=lab))
    _b += nb
TOTAL_BEATS = _b          # 46
TOTAL = TOTAL_BEATS * BEAT

TITLE_IN, TITLE_LOCK, TITLE_OUT = 0.15, 2 * BEAT, 4.6 * BEAT
LOGO_IN = SHOTS[-1]["t0"] + 1 * BEAT
LOGO_HIT = LOGO_IN + 1 * BEAT
