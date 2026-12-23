#!/usr/bin/env python3
"""Orchid Spare Parts - spot #16 "Suction" (full reel re-edit, people kept, no on-screen text).

Built on what the part does, suction: at each section change the frame is drawn into the
centre in a tightening swirl, collapses to a point, and the next shot breathes back out of
that point, with thin pressure rings rippling outward; other cuts are staggered horizontal
slices sliding away, a zoom-through (the old shot rushes past the camera while the new one
settles behind it), or a hard cut with a punch-in on the beat. No labels, as asked. The last
shot is drawn into the centre and the real logo breathes out of it.
120 BPM afro-house score. The whole reel is kept in order and in its original colour; only the
source's black dips, one bright flash and its old logo slate are dropped. Each shot is retimed
slightly to whole beats.
usage: render.py SOURCE.mp4 WORKDIR OUT_SILENT.mp4 LOGO_DIR [preview t,..]
"""
import math, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SRC, WORK, OUT, LOGO = sys.argv[1:5]
W, H, FPS = 1080, 1920, 30
SW, SH = 720, 1280
BEAT = 60 / 120
RED = np.array([196, 22, 28], np.float32) / 255
WHITE = np.array([0.97, 0.97, 0.96], np.float32)

# every shot of the reel, in order (source dips / flash / old slate left out)
BOUNDS = [(0.00, 0.90), (0.90, 1.833), (1.833, 2.833), (2.833, 3.867), (3.867, 4.80), (4.80, 5.933),
          (5.933, 7.10), (7.10, 8.22), (8.43, 12.667), (12.667, 16.433), (16.433, 19.233), (19.233, 22.70),
          (22.70, 25.333), (25.333, 27.60), (27.60, 30.333), (30.333, 33.40), (33.40, 36.233), (36.233, 39.467),
          (39.467, 42.567), (42.567, 45.933), (45.933, 49.533), (49.533, 52.30), (52.30, 55.033), (55.033, 57.833),
          (57.833, 60.433), (60.433, 63.067), (63.067, 65.533), (65.533, 68.15), (68.45, 70.70), (70.95, 73.25),
          (73.50, 75.95)]
SECTIONS = {8, 11, 15, 20, 28}   # CAD, indicator setup, machining, finishing passes, finished part in hand
TRANS_CYCLE = ["kick", "slices", "kick", "through"]
EXTRA = {9: -2, 11: 2, 19: 2}

SHOTS, t = [], 0.0
for i, (a, b) in enumerate(BOUNDS):
    a2, b2 = a + (0.04 if a > 0 else 0), b - 0.04
    beats = max(2, 2 * round((b2 - a2) / BEAT / 2)) + EXTRA.get(i, 0)
    sec = i in SECTIONS
    tr = "open" if i == 0 else ("suck" if sec else ("kick" if i < 8 else TRANS_CYCLE[i % 4]))
    sgn = 1 if i % 2 == 0 else -1
    mode = i % 3
    if mode == 0:
        cam = dict(s=(1.05, 1.14), cx=(-10 * sgn, 10 * sgn), cy=(6, -6), r=(-0.6 * sgn, 0.4 * sgn), k=(0.02 * sgn, -0.01 * sgn))
    elif mode == 1:
        cam = dict(s=(1.13, 1.05), cx=(0, 0), cy=(-10, 10), r=(0.4 * sgn, -0.4 * sgn), kx=(0.02 * sgn, -0.015 * sgn))
    else:
        cam = dict(s=(1.08, 1.11), cx=(16 * sgn, -16 * sgn), cy=(0, 0), r=(0.2 * sgn, -0.3 * sgn), k=(-0.03 * sgn, 0.02 * sgn))
    SHOTS.append(dict(t=(t, t + beats * BEAT), src=(a2, b2), tr=tr, sec=sec, cam=cam, beats=beats))
    t += beats * BEAT
END_T = t
END_BEATS = 12
DUR = END_T + END_BEATS * BEAT
NF = int(round(DUR * FPS))
HITS = [s["t"][0] for s in SHOTS if s["sec"]] + [END_T]


def clamp(x, a=0.0, b=1.0): return min(max(x, a), b)
def ease(x): x = clamp(x); return x * x * (3 - 2 * x)
def ease_out(x, p=3): return 1 - (1 - clamp(x)) ** p
def ease_in(x, p=3): return clamp(x) ** p
def ease_io(x): x = clamp(x); return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2
def lerp(a, b, x): return a + (b - a) * x
def to_pil(a): return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
def to_np(im): return np.asarray(im).astype(np.float32) / 255


def decode(a, b, name):
    path = os.path.join(WORK, name + ".npy")
    if not os.path.exists(path):
        start = max(a - 0.05, 0)
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{b - start + 0.05:.3f}", "-i", SRC,
               "-vf", f"fps={FPS},scale={SW}:{SH}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        raw = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
        np.save(path, np.frombuffer(raw, np.uint8).reshape(-1, SH, SW, 3))
        open(path + ".start", "w").write(str(start))
    return np.load(path, mmap_mode="r"), float(open(path + ".start").read())


CLIPS = []


def load_all():
    CLIPS.clear()
    for i, s in enumerate(SHOTS):
        CLIPS.append(decode(*s["src"], f"s{i:02d}"))


def sample(i, src_t):
    arr, start = CLIPS[i]
    a, b = SHOTS[i]["src"]
    src_t = min(max(src_t, a), b)
    f = min(max((src_t - start) * FPS, 0), len(arr) - 1.001)
    i0 = int(f); w = f - i0
    if w < 0.1: return np.asarray(arr[i0])
    if w > 0.9: return np.asarray(arr[i0 + 1])
    return (arr[i0] * (1 - w) + arr[i0 + 1] * w).astype(np.uint8)


def quad(s, cx, cy, r, k, kx):
    for _ in range(80):
        hw, hh = SW / 2 / s, SH / 2 / s
        pts = [(-hw * (1 + k), -hh * (1 + kx)), (-hw * (1 - k), hh * (1 + kx)),
               (hw * (1 - k), hh * (1 - kx)), (hw * (1 + k), -hh * (1 - kx))]
        c, si = math.cos(math.radians(r)), math.sin(math.radians(r))
        out = [(SW / 2 + cx + x * c - y * si, SH / 2 + cy + x * si + y * c) for x, y in pts]
        if all(1 <= x <= SW - 1 and 1 <= y <= SH - 1 for x, y in out): return out
        s *= 1.01
    return out


def shake(t):
    dx = dy = 0.0
    for ti in HITS:
        d = t - ti
        if 0 <= d < 0.35:
            a = math.exp(-d * 11); dx += a * 4 * math.sin(d * 80); dy += a * 6 * math.sin(d * 61 + 1)
    return dx, dy


yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
RAD = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 * 0.8 + ((yy - H / 2) / (H / 2)) ** 2)
VIGN = (1 - 0.35 * np.clip(RAD - 0.45, 0, 1) ** 1.5)[..., None].astype(np.float32)
ROWS = np.arange(H, dtype=np.float32)
PX, PY = xx - W / 2, yy - H / 2
PR = np.sqrt(PX ** 2 + PY ** 2)


def frame_for(i, t, extra=1.0):
    sh = SHOTS[i]; t0, t1 = sh["t"]
    u = (t - t0) / (t1 - t0)
    a, b = sh["src"]
    frame = sample(i, a + (b - a) * u)
    e = ease(u) * 0.5 + u * 0.5
    cam = sh["cam"]
    g = {k: lerp(*cam.get(k, (0, 0)), e) for k in ("cx", "cy", "r", "k", "kx")}
    dx, dy = shake(t)
    if sh["tr"] == "kick":  # punch-in on the cut, settles in a quarter second
        extra *= 1 + 0.06 * (1 - ease_out((t - t0) / 0.28, 3))
    q = quad(lerp(*cam["s"], e) * extra, g["cx"] + dx, g["cy"] + dy, g["r"], g["k"], g["kx"])
    im = Image.fromarray(frame).transform((W, H), Image.QUAD, [c for p in q for c in p], Image.BICUBIC)
    return to_np(im)





# ----------------------------------------------------------------- transitions (no flash, no whoosh)
TW = {"suck": 0.40, "slices": 0.26, "through": 0.26, "kick": 0.0, "open": 0.0}
XS = np.arange(W, dtype=np.float32)[None, :]
YS = np.arange(H, dtype=np.float32)[:, None]
DX, DY = XS - W / 2, YS - H / 2
RR = np.sqrt(DX ** 2 + DY ** 2) + 1e-3
TH = np.arctan2(DY, DX)
RMAX = math.hypot(W / 2, H / 2)
ROWI = np.broadcast_to(np.arange(H)[:, None], (H, W))


def footage(t):
    idx = max(i for i, s in enumerate(SHOTS) if s["t"][0] <= t + 1e-6)
    t0, t1 = SHOTS[idx]["t"]
    d = t - t0
    if idx + 1 < len(SHOTS):
        tr = SHOTS[idx + 1]["tr"]; h = TW[tr]
        if h and t > t1 - h:
            return trans(tr, idx, idx + 1, t, (t - (t1 - h)) / (2 * h))
    tr = SHOTS[idx]["tr"]; h = TW[tr]
    if h and d < h and idx > 0:
        return trans(tr, idx - 1, idx, t, (d + h) / (2 * h))
    img = frame_for(idx, t)
    if tr == "open": img = img * ease(d / 0.4)
    return img


def warp(img, g, swirl):
    """Sample img at radius r*g(r) and angle theta+swirl(r): g>1 pulls the picture into the centre."""
    rs = RR * g
    ths = TH + swirl
    xs = W / 2 + rs * np.cos(ths); ys = H / 2 + rs * np.sin(ths)
    inside = ((xs >= 0) & (xs < W - 1) & (ys >= 0) & (ys < H - 1)).astype(np.float32)[..., None]
    xi = np.clip(xs, 0, W - 1).astype(np.int32); yi = np.clip(ys, 0, H - 1).astype(np.int32)
    out = img[yi, xi] * inside + 0.025 * (1 - inside)
    # soft edge where the picture ends
    return out


def suck(img, q, out_phase=False):
    """q 0->1: picture drawn into the centre (or, out_phase, breathing out of it as q goes 1->0)."""
    k = q ** 2
    g = 1 + 14 * k * (1 + 0.6 * np.exp(-RR / 500))          # stronger pull near the centre
    sw = (1.0 if not out_phase else -1.0) * 2.4 * k * np.exp(-RR / 700)
    o = warp(img, g, sw)
    o = o * (1 - 0.5 * k)
    return o


def rings_at(img, d, amp=1.0):
    """thin pressure rings expanding from the centre, d seconds after a hit."""
    if not (0 <= d < 1.2): return img
    for j in range(3):
        dj = d - j * 0.09
        if dj < 0: continue
        r = 40 + dj * 1500
        a = amp * (1 - ease(dj / 0.9)) * (0.9 if j == 0 else 0.5)
        if a <= 0.01: continue
        ring = np.exp(-((RR - r) / (2.2 if j else 3.2)) ** 2)[..., None] * a
        col = RED if j == 0 else WHITE
        img = img * (1 - ring) + col * ring
    return img


def rings(img, t):
    for ti in HITS[:-1]:
        img = rings_at(img, t - ti)
    return img


def trans(tr, a, b, t, p):
    p = clamp(p)
    if tr == "suck":
        if p < 0.5:
            q = ease_in(p / 0.5, 2)
            return suck(frame_for(a, t), q)
        q = 1 - ease_out((p - 0.5) / 0.5, 3)
        return suck(frame_for(b, t), q, out_phase=True)
    if tr == "slices":  # 10 horizontal slices of A slide out to the left one after another, B behind
        q = ease_io(p)
        A = frame_for(a, t); B = frame_for(b, t, lerp(1.08, 1.0, q)) * lerp(0.65, 1, q)
        out = B.copy(); n = 10; hh = H // n
        for j in range(n):
            lag = (j if (j % 2 == 0) else n - j) / n * 0.35
            qq = ease_in(clamp((p - lag) / 0.65), 2)
            dx = int(qq * (W + 40))
            if dx >= W: continue
            y0, y1 = j * hh, (j + 1) * hh if j < n - 1 else H
            out[y0:y1, :W - dx] = A[y0:y1, dx:]
            if dx > 0: out[y0:y1, max(W - dx - 4, 0):W - dx] = RED
        return out
    if tr == "through":  # A rushes past the camera and fades; B settles in behind
        q = ease_io(p)
        A = frame_for(a, t, lerp(1.0, 1.7, ease_in(p, 2)))
        B = frame_for(b, t, lerp(0.86, 1.0, ease_out(p, 3)))
        al = ease(clamp((p - 0.2) / 0.6))
        return A * (1 - al) + B * al
    return frame_for(b, t)


# ----------------------------------------------------------------- end card
_logo = {}


def logo():
    if not _logo:
        for n in ("bar", "orchid", "spare"):
            _logo[n] = to_np(Image.open(os.path.join(LOGO, n + ".png")))
    return _logo


def blur(img, r):
    small = to_pil(img).resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(r / 4))
    return to_np(small.resize((W, H), Image.BILINEAR))





def end_frame(t):
    u = t - END_T
    last = len(SHOTS) - 1
    a, b = SHOTS[last]["src"]
    fr = sample(last, b)
    q = quad(lerp(1.12, 1.2, clamp(u / 5)), 0, 0, lerp(-0.3, 0.3, clamp(u / 5)), 0.02, 0)
    sharp = to_np(Image.fromarray(fr).transform((W, H), Image.QUAD, [c for pt in q for c in pt], Image.BICUBIC))
    if u < 0.45:                                    # last shot drawn into the centre
        return suck(sharp, ease_in(u / 0.45, 2))
    img = blur(sharp, 44) * 0.16
    L = logo()
    lh, lw = L["bar"].shape
    sc = 1.08 * lerp(1.0, 1.03, ease(u / 6))
    tw_, th_ = min(int(lw * sc), W - 40), int(lh * sc)
    ox, oy = (W - tw_) // 2, int(H * 0.47) - th_ // 2

    def up(a_):
        return to_np(to_pil(a_).resize((tw_, th_), Image.LANCZOS))
    mt = np.clip(up(L["orchid"]) + up(L["spare"]), 0, 1)
    mb = up(L["bar"])
    pb = ease_out((u - 1.25) / 0.45, 3)
    bys, bxs = np.nonzero(mb > 0.05)
    bx0, bx1 = bxs.min(), bxs.max() + 1
    bc = (bx0 + bx1) / 2; hw = (bx1 - bx0) / 2 * pb + 0.5
    cols = np.arange(tw_, dtype=np.float32)[None, :]
    a2 = (mb * np.clip(hw - np.abs(cols - bc) + 0.5, 0, 1))[..., None]
    a1 = mt[..., None]
    gx = cols[..., None] + np.arange(th_)[:, None, None] * 0.6
    gl = np.exp(-((gx - lerp(-200, tw_ + 200, ease((u - 2.4) / 0.9))) / 45) ** 2) * 0.35
    card = img.copy()
    reg = card[oy:oy + th_, ox:ox + tw_]
    shd = to_np(to_pil(np.clip(a1[..., 0] + a2[..., 0], 0, 1)).filter(ImageFilter.GaussianBlur(6)))[..., None]
    reg = reg * (1 - 0.5 * np.roll(shd, 6, 0))
    reg = reg * (1 - a1) + a1 * (WHITE + gl)
    reg = reg * (1 - a2) + a2 * (RED + gl * 0.5)
    card[oy:oy + th_, ox:ox + tw_] = reg
    # the card (with the logo) breathes out of the centre point
    qo = 1 - ease_out((u - 0.45) / 0.7, 3)
    img = suck(card, qo, out_phase=True) if qo > 0.001 else card
    img = rings_at(img, u - 0.45, 0.9)
    return img * (1 - ease((u - (END_BEATS * BEAT - 0.6)) / 0.6))


# ----------------------------------------------------------------- assembly
def render_frame(n):
    t = n / FPS
    if t < END_T:
        img = rings(footage(t), t) * VIGN
    else:
        img = end_frame(t) * (0.6 + 0.4 * VIGN)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def worker(job):
    a, b, path = job
    load_all()
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "14",
                          "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for n in range(a, b):
        p.stdin.write(render_frame(n).tobytes())
    p.stdin.close(); p.wait()
    return path


if __name__ == "__main__":
    os.makedirs(WORK, exist_ok=True)
    load_all()
    print(f"duration {DUR:.2f}s end {END_T:.2f}s ({END_T / BEAT:.1f} beats) beats {[s['beats'] for s in SHOTS]}")
    print("cut beats", [round(s['t'][0] / BEAT) for s in SHOTS], "sections", [round(s['t'][0] / BEAT) for s in SHOTS if s['sec']])
    print("speeds", [round((s['src'][1] - s['src'][0]) / (s['t'][1] - s['t'][0]), 2) for s in SHOTS])
    if len(sys.argv) > 6 and sys.argv[5] == "preview":
        for tt in [float(x) for x in sys.argv[6].split(",")]:
            Image.fromarray(render_frame(int(round(tt * FPS)))).save(os.path.join(WORK, f"prev_{tt:05.2f}.jpg"), quality=88)
        sys.exit(0)
    bounds = np.linspace(0, NF, 5).astype(int)
    jobs = [(bounds[i], bounds[i + 1], os.path.join(WORK, f"chunk{i}.mp4")) for i in range(4)]
    with Pool(4) as pool:
        parts = pool.map(worker, jobs)
    lst = os.path.join(WORK, "chunks.txt")
    open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", OUT], check=True)
    print("done", OUT)



