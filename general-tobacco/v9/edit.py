"""General Tobacco Karachi — v9 "LINE & TAG" (packing line).

Source: 'Zaawansowana Maszyna Do Pakowania Papierosów' (47.3 s, 720x1280, 29.97 fps, five long hand-held moves):
packer hopper -> packing machine -> pack conveyor -> cartoner (pack grouping, carton blank + tear tape) ->
carton output. The sister company's end card (44-47 s) is dropped: the brand on screen is General Tobacco Karachi.
Client: full reel, keep people, colours only corrected. The five long moves are kept whole and cut inside on the
beat with reframes (cut-ins on details), so nothing of the reel is lost.
"""
FPS = 30
W, H = 1080, 1920
BPM = 92
BEAT = 60.0 / BPM
RED = (0.80, 0.05, 0.09)
PAPER = (0.99, 0.985, 0.975)
TDUR = {"open": 18, "dot": 16, "conveyor": 14, "line": 12, "punch": 0}

# real shots: (name, frames available, transition in)
REAL = [("hopper", 277, "open"), ("packer", 365, "dot"), ("transfer", 186, "conveyor"), ("cartoner", 313, "line"),
        ("output", 178, "dot")]

# cut-ins inside each real shot: list of (beats, camera (cx, cy, zoom) start -> end, label)
# zoom 1.0 = full stabilised frame; cut-ins stay <= 1.28 (720p source)
CUTS = {
    "hopper": [(4, ((0.5, 0.40, 1.00), (0.5, 0.46, 1.04)), "HOPPER FEED"),
               (3, ((0.45, 0.42, 1.26), (0.45, 0.46, 1.22)), "HOPPER FEED"),
               (None, ((0.5, 0.55, 1.04), (0.5, 0.5, 1.00)), "HOPPER FEED")],
    "packer": [(4, ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05)), "PACK FORMING"),
               (3, ((0.40, 0.55, 1.26), (0.42, 0.55, 1.20)), "PACK FORMING"),
               (4, ((0.5, 0.5, 1.05), (0.5, 0.5, 1.00)), "PACK FORMING"),
               (None, ((0.55, 0.48, 1.22), (0.55, 0.50, 1.16)), "PACK FORMING")],
    "transfer": [(4, ((0.5, 0.5, 1.00), (0.5, 0.45, 1.05)), "PACK TRANSFER"),
                 (None, ((0.5, 0.42, 1.24), (0.5, 0.40, 1.18)), "PACK TRANSFER")],
    "cartoner": [(4, ((0.5, 0.5, 1.00), (0.5, 0.5, 1.05)), "PACK GROUPING"),
                 (3, ((0.45, 0.55, 1.25), (0.47, 0.55, 1.20)), "PACK GROUPING"),
                 (None, ((0.5, 0.5, 1.04), (0.5, 0.52, 1.00)), "CARTONING")],
    "output": [(None, ((0.5, 0.5, 1.00), (0.5, 0.56, 1.08)), "CARTON OUTPUT")],
}
FOCUS = {"packer": (0.5, 0.80), "output": (0.5, 0.80), "hopper": (0.5, 0.80)}   # card grows from the station dot

SHOTS = []
_b = 0.0
for ri, (name, n, tin) in enumerate(REAL):
    tail = TDUR[REAL[ri + 1][2]] if ri + 1 < len(REAL) else 0
    total = int(((n - tail - 1) / FPS) / (BEAT / 4)) / 4       # whole 16ths that fit, keeping a transition tail
    if ri == len(REAL) - 1:
        total = int(((n - 1) / FPS) / (BEAT / 4)) / 4
    used = 0.0
    a = 1
    for ci, (nb, cam, lab) in enumerate(CUTS[name]):
        nb = total - used if nb is None else nb
        SHOTS.append(dict(i=len(SHOTS), name=name, a=a + int(round(used * BEAT * FPS)), b0=_b, t0=_b * BEAT,
                          d=nb * BEAT, tin=tin if ci == 0 else "punch", label=lab, cam=cam,
                          foc=FOCUS.get(name, (0.5, 0.5)), real=ri))
        _b += nb
        used += nb
TOTAL_BEATS = _b
TOTAL = TOTAL_BEATS * BEAT

GROUPS = []
for s in SHOTS:
    if not GROUPS or GROUPS[-1][0] != s["label"]:
        GROUPS.append([s["label"], s["i"], s["i"]])
    else:
        GROUPS[-1][2] = s["i"]

LOGO_IN = SHOTS[-1]["t0"] + 4 * BEAT
LOGO_HIT = LOGO_IN + 1 * BEAT

if __name__ == "__main__":
    for s in SHOTS:
        print(f"{s['name']:9s} a={s['a']:4d} b0={s['b0']:6.2f} beats={s['d'] / BEAT:5.2f} t0={s['t0']:6.2f} {s['tin']:8s} {s['label']}")
    print("TOTAL", TOTAL_BEATS, round(TOTAL, 2), "s; labels", [g[0] for g in GROUPS], "logo", round(LOGO_IN, 2))
