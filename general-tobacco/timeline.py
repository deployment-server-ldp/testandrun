"""Edit decision list for the General Tobacco Karachi factory commercial.

Theme v1 "CRIMSON PRECISION": dark luxe grade, 120 BPM pulse, every cut on a beat,
Inter Display kinetic type for the brand only (no captions), human shots removed.
Shared by render_video.py and render_audio.py so picture and sound stay in sync.
"""

FPS = 30
W, H = 1080, 1920
BPM = 120
BEAT = 60.0 / BPM

INTRO = 3.5      # kinetic title over the cigarette macro
STAMP = 0.0      # v1.1: "GT" monogram stamp removed on client request
OUTRO = 4.0      # warehouse hero + logo lock

# Each shot: source in/out (s, e), output duration d, time-ramp, camera move, transition IN.
# cam: z=(zoom0, zoom1) x/y=(pan0, pan1) as fraction of frame, r=(deg0, deg1),
#      yaw/pitch=(k0, k1) subtle perspective (2.5D parallax swing).
# Human segments skipped: 13.1-16.5 (arm + operator) and 48.6-50.4 (worker in warehouse).
SHOTS = [
    dict(s=1.65, e=4.10, d=2.0, ramp="lin",  tin="zoom",
         cam=dict(z=(1.05, 1.22), y=(0.02, -0.01), yaw=(-0.00010, 0.00008), r=(-0.6, 0.4))),
    dict(s=4.15, e=5.10, d=0.5, ramp="lin",  tin="whip_l",
         cam=dict(z=(1.15, 1.25), x=(0.02, -0.02))),
    dict(s=5.15, e=7.10, d=1.5, ramp="out",  tin="cut",
         cam=dict(z=(1.25, 1.08), r=(1.2, -0.4), pitch=(0.00008, -0.00004))),
    dict(s=7.20, e=9.60, d=1.5, ramp="lin",  tin="zoom",
         cam=dict(z=(1.08, 1.22), r=(-1.5, 1.0))),
    dict(s=9.65, e=11.08, d=1.0, ramp="in",  tin="flash",
         cam=dict(z=(1.10, 1.18), x=(-0.02, 0.02), yaw=(0.0001, -0.0001))),
    dict(s=11.15, e=13.05, d=2.0, ramp="out", tin="whip_u", hero=True,
         cam=dict(z=(1.30, 1.06), y=(-0.03, 0.02), pitch=(0.00012, 0.0))),
    dict(s=16.60, e=18.60, d=1.0, ramp="lin", tin="leak",
         cam=dict(z=(1.06, 1.16), yaw=(-0.00012, 0.00006))),
    dict(s=18.70, e=19.55, d=0.5, ramp="lin", tin="cut",
         cam=dict(z=(1.18, 1.26))),
    dict(s=19.65, e=21.60, d=1.0, ramp="lin", tin="whip_r",
         cam=dict(z=(1.10, 1.20), y=(0.02, -0.02))),
    dict(s=21.70, e=23.65, d=1.0, ramp="in",  tin="cut",
         cam=dict(z=(1.20, 1.08), x=(0.02, -0.01), r=(0.8, -0.8))),
    dict(s=23.75, e=25.55, d=1.0, ramp="lin", tin="zoom",
         cam=dict(z=(1.06, 1.18), yaw=(0.0001, -0.00008))),
    dict(s=26.60, e=28.10, d=1.0, ramp="in",  tin="glitch",
         cam=dict(z=(1.12, 1.22), r=(-0.8, 0.8))),
    # --- music drop lands here (GT stamp removed in v1.1) ---
    dict(s=29.66, e=30.70, d=0.5, ramp="lin", tin="flash",
         cam=dict(z=(1.20, 1.10))),
    dict(s=30.76, e=32.05, d=1.0, ramp="lin", tin="cut",
         cam=dict(z=(1.08, 1.20), x=(-0.02, 0.02))),
    dict(s=33.13, e=34.25, d=1.0, ramp="lin", tin="whip_l",
         cam=dict(z=(1.10, 1.18), yaw=(-0.0001, 0.0001))),
    dict(s=34.33, e=35.25, d=0.5, ramp="lin", tin="cut",
         cam=dict(z=(1.15, 1.22))),
    dict(s=38.26, e=40.22, d=1.5, ramp="out", tin="flash", hero=True,
         cam=dict(z=(1.28, 1.06), r=(1.0, -0.5), pitch=(-0.0001, 0.00004))),
    dict(s=40.30, e=42.05, d=1.0, ramp="lin", tin="whip_u",
         cam=dict(z=(1.08, 1.18), y=(0.02, -0.02))),
    dict(s=42.16, e=43.60, d=1.0, ramp="in",  tin="cut",
         cam=dict(z=(1.18, 1.08), r=(-0.6, 0.6))),
    dict(s=44.03, e=46.80, d=1.5, ramp="lin", tin="zoom", hero=True,
         cam=dict(z=(1.05, 1.20), yaw=(0.00012, -0.00006), y=(0.01, -0.02))),
    dict(s=46.90, e=48.35, d=1.0, ramp="in",  tin="leak",
         cam=dict(z=(1.10, 1.22), x=(0.02, -0.02))),
    # outro: warehouse full of finished cartons, human-free tail only
    dict(s=50.45, e=51.25, d=OUTRO, ramp="lin", tin="whip_u", outro=True,
         cam=dict(z=(1.04, 1.30), y=(0.0, 0.03), pitch=(0.00006, -0.00004))),
]

STAMP_AFTER = None  # stamp removed
DROP_SHOT = 12     # shot where the second half of the music drops


def build():
    """Return list of segments with absolute output start times."""
    segs = []
    t = 0.0
    segs.append(dict(kind="intro", t0=t, d=INTRO))
    t += INTRO
    for i, sh in enumerate(SHOTS):
        segs.append(dict(kind="shot", t0=t, idx=i, **sh))
        t += sh["d"]
        if i == STAMP_AFTER:
            segs.append(dict(kind="stamp", t0=t, d=STAMP))
            t += STAMP
    return segs, t


if __name__ == "__main__":
    segs, total = build()
    for s in segs:
        print(f"{s['t0']:6.2f}  {s['kind']:6s} {s.get('tin', ''):8s} d={s['d']}")
    print("total", total)
