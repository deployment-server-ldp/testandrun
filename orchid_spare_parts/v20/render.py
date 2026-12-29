#!/usr/bin/env python3
"""Orchid Spare Parts - spot #19 "Stepdown" (full reel re-edit, people kept, no on-screen text).

Built on how the part is roughed out, in step-downs: at each section change the next shot opens
inside a milled pocket of four rounded terraces, each one a step deeper (smaller, darker, with
an inner wall shadow), so the frame gets real depth; the terraces then open out flat. After each
section hit a slim Z-depth ruler on the right edge steps its red marker down four levels.
Other cuts are a tilt (the old shot swings up and away like a hinged guard door, the new one
underneath) or a hard cut with a punch-in on the beat. At the end the last shot steps down
into a dark card with the real logo. No labels, as asked. 131 BPM acid-breaks score.
The whole reel is kept in order and in its original colour (it has no flashes, dips or slate
to drop). Each shot is retimed slightly to whole beats.
usage: render.py SOURCE.mp4 WORKDIR OUT_SILENT.mp4 LOGO_DIR [preview t,..]
"""
import math, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SRC, WORK, OUT, LOGO = sys.argv[1:5]
W, H, FPS = 1080, 1920, 30
SW, SH = 720, 1280
BEAT = 60 / 131
RED = np.array([196, 22, 28], np.float32) / 255
WHITE = np.array([0.97, 0.97, 0.96], np.float32)

# every shot of the reel, in order
CUTS = [0, 1.80, 4.267, 6.533, 7.883, 9.50, 11.40, 13.267, 15.233, 17.833, 20.30, 24.60]
BOUNDS = list(zip(CUTS, CUTS[1:]))
SECTIONS = {1, 5, 8}   # dial-indicator setup, machining starts, pocket close-up
TRANS_CYCLE = ["kick", "tilt"]
BEATS = [4, 5, 5, 3, 3, 4, 4, 4, 6, 5, 9]

SHOTS, t = [], 0.0
for i, (a, b) in enumerate(BOUNDS):
    a2, b2 = a + (0.04 if a > 0 else 0), b - 0.04
    beats = BEATS[i]
    sec = i in SECTIONS
    tr = "open" if i == 0 else ("step" if sec else TRANS_CYCLE[i % 2])
    sgn = 1 if i % 2 == 0 else -1
    mode = i % 3
    if mode == 0:
        cam = dict(s=(1.05, 1.13), cx=(-12 * sgn, 12 * sgn), cy=(4, -4), r=(-0.5 * sgn, 0.4 * sgn), k=(0.025 * sgn, -0.01 * sgn))
    elif mode == 1:
        cam = dict(s=(1.12, 1.05), cx=(0, 0), cy=(-12, 12), r=(0.4 * sgn, -0.3 * sgn), kx=(0.02 * sgn, -0.015 * sgn))
    else:
        cam = dict(s=(1.07, 1.11), cx=(18 * sgn, -18 * sgn), cy=(0, 0), r=(0.2 * sgn, -0.3 * sgn), k=(-0.03 * sgn, 0.02 * sgn))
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
TW = {"step": 0.42, "tilt": 0.26, "kick": 0.0, "open": 0.0}
XS = np.arange(W, dtype=np.float32)[None, :]
YS = np.arange(H, dtype=np.float32)[:, None]
AX, AY = np.abs(XS - W / 2), np.abs(YS - H / 2)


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


def rrect_sdf(hw, hh, r):
    qx = AX - (hw - r); qy = AY - (hh - r)
    out = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2)
    return out + np.minimum(np.maximum(qx, qy), 0) - r


def stepdown(A, Bs, p, K=4):
    """Bs: list of K images of the new shot, outermost (shallow) first, deeper ones smaller.
    p 0->1: the pocket opens from the centre, terraces separate, then flatten out past the frame."""
    g = 1.22 * ease_io(p)
    sep = math.sin(math.pi * clamp(p)) * 0.17              # terrace spacing, largest mid-way
    out = A.copy()
    for k in range(K):
        f = max(g * (1 - k * sep), 0)
        if f <= 0.002: break
        hw, hh = W / 2 * f, H / 2 * f * 0.92
        r = min(30 + 90 * f, hw, hh)
        d = rrect_sdf(hw, hh, r)
        m = np.clip(0.5 - d, 0, 1)[..., None]
        depth = k * sep / 0.17
        img = Bs[k] * (1 - 0.13 * depth)
        # inner wall shadow cast by the terrace above, heavier on the top edge
        wall = np.exp(np.minimum(d, 0) / (14 + 6 * k))[..., None] * (0.55 if k else 0.35) * (sep / 0.17)
        top = (YS < H / 2)[..., None] * 0.25 * wall
        img = img * (1 - wall - top)
        out = out * (1 - m) + img * m
        if k == 0:
            rim = np.clip(1 - np.abs(d + 1.5) / 2.0, 0, 1)[..., None] * (1 - ease((p - 0.75) / 0.25))
            out = out * (1 - rim) + RED * rim
    return out


def persp_coeffs(dst):
    """coefficients for PIL PERSPECTIVE mapping output points dst (TL, TR, BR, BL) to the source corners."""
    src = [(0, 0), (W, 0), (W, H), (0, H)]
    M = []; v = []
    for (x, y), (u, w_) in zip(dst, src):
        M.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); v.append(u)
        M.append([0, 0, 0, x, y, 1, -w_ * x, -w_ * y]); v.append(w_)
    return np.linalg.solve(np.array(M, float), np.array(v, float)).tolist()


ONES = None


def tilt(A, B, p):
    """A swings up about its top edge toward the camera, like a hinged guard door; B underneath."""
    global ONES
    e = ease_in(clamp(p), 2.2) if p < 1 else 1.0
    if e >= 0.999: return B
    ang = e * math.pi / 2
    yb = H * math.cos(ang)                       # bottom edge rises
    grow = W * 0.16 * math.sin(ang)              # and comes toward camera (wider)
    dst = [(-W * 0.01 * e, 0), (W + W * 0.01 * e, 0), (W + grow, yb), (-grow, yb)]
    c = persp_coeffs(dst)
    Ai = to_pil(A).transform((W, H), Image.PERSPECTIVE, c, Image.BICUBIC)
    if ONES is None: ONES = Image.new("L", (W, H), 255)
    mk = to_np(ONES.transform((W, H), Image.PERSPECTIVE, c, Image.BILINEAR))[..., None]
    shade = 1 - 0.45 * math.sin(ang)
    sh = np.clip(1 - (YS - yb) / 260, 0, 1)[..., None] * 0.5 * math.sin(ang) * (YS > yb)[..., None]
    base = B * (1 - sh)
    out = base * (1 - mk) + to_np(Ai) * shade * mk
    edge = np.clip(1 - np.abs(YS - yb) / 2.5, 0, 1)[..., None] * mk.max() * (YS <= yb + 3)[..., None]
    return out * (1 - edge) + RED * edge


def depth_ruler(img, t):
    """after a section hit a slim Z ruler appears at the right edge and its red marker steps down 4 levels."""
    for ti in HITS[:-1]:
        d = t - ti
        if 0.15 <= d < 1.6:
            a = ease((d - 0.15) / 0.2) * (1 - ease((d - 1.2) / 0.4))
            x0, y0, y1 = W - 70, int(H * 0.30), int(H * 0.70)
            img[y0:y1, x0:x0 + 2] = img[y0:y1, x0:x0 + 2] * (1 - 0.8 * a) + WHITE * 0.8 * a
            for k in range(9):
                yy = int(lerp(y0, y1, k / 8)); ln = 18 if k % 2 == 0 else 10
                img[yy:yy + 2, x0 - ln:x0] = img[yy:yy + 2, x0 - ln:x0] * (1 - 0.8 * a) + WHITE * 0.8 * a
            step = min(int((d - 0.15) / (BEAT / 2)), 4)
            ym = int(lerp(y0, y1, min(step, 4) / 4))
            img[ym - 3:ym + 3, x0 - 34:x0 + 2] = img[ym - 3:ym + 3, x0 - 34:x0 + 2] * (1 - a) + RED * a
    return img


def trans(tr, a, b, t, p):
    p = clamp(p)
    if tr == "step":
        A = frame_for(a, t, lerp(1.0, 1.06, p))
        Bs = [frame_for(b, t, lerp(1.0, 1.0 - 0.05 * k, math.sin(math.pi * p))) for k in range(4)]
        return stepdown(A, Bs, p)
    if tr == "tilt":
        A = frame_for(a, t); B = frame_for(b, t, lerp(1.06, 1.0, ease_out(p)))
        return tilt(A, B, p)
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






def logo_card(u, bg):
    L = logo()
    lh, lw = L["bar"].shape
    sc = 1.08 * lerp(1.0, 1.03, ease(u / 6))
    tw_, th_ = min(int(lw * sc), W - 40), int(lh * sc)
    ox, oy = (W - tw_) // 2, int(H * 0.47) - th_ // 2

    def up(a_):
        return to_np(to_pil(a_).resize((tw_, th_), Image.LANCZOS))
    mt = np.clip(up(L["orchid"]) + up(L["spare"]), 0, 1)
    mb = up(L["bar"])
    pb = ease_out((u - 1.3) / 0.45, 3)
    bys, bxs = np.nonzero(mb > 0.05)
    bx0, bx1 = bxs.min(), bxs.max() + 1
    cols = np.arange(tw_, dtype=np.float32)[None, :]
    a2 = (mb * np.clip(bx0 + (bx1 - bx0) * pb - cols + 0.5, 0, 1))[..., None]     # bar grows left to right
    a1 = mt[..., None]
    gx = cols[..., None] + np.arange(th_)[:, None, None] * 0.6
    gl = np.exp(-((gx - lerp(-200, tw_ + 200, ease((u - 2.3) / 0.9))) / 45) ** 2) * 0.35
    card = bg.copy()
    reg = card[oy:oy + th_, ox:ox + tw_]
    shd = to_np(to_pil(np.clip(a1[..., 0] + a2[..., 0], 0, 1)).filter(ImageFilter.GaussianBlur(6)))[..., None]
    reg = reg * (1 - 0.5 * np.roll(shd, 6, 0))
    reg = reg * (1 - a1) + a1 * (WHITE + gl)
    reg = reg * (1 - a2) + a2 * (RED + gl * 0.5)
    card[oy:oy + th_, ox:ox + tw_] = reg
    return card



def end_frame(t):
    u = t - END_T
    last = len(SHOTS) - 1
    a, b = SHOTS[last]["src"]
    fr = sample(last, b)
    q = quad(lerp(1.12, 1.2, clamp(u / 5)), 0, 0, lerp(-0.3, 0.3, clamp(u / 5)), 0.02, 0)
    sharp = to_np(Image.fromarray(fr).transform((W, H), Image.QUAD, [c for pt in q for c in pt], Image.BICUBIC))
    bg = blur(sharp, 44) * 0.16
    card = logo_card(u, bg)
    if u < 0.9:                                     # the last shot steps down into the logo card
        pp = ease(u / 0.9)
        return stepdown(sharp, [card * (1 - 0.0 * k) for k in range(4)], pp)
    return card * (1 - ease((u - (END_BEATS * BEAT - 0.6)) / 0.6))


# ----------------------------------------------------------------- assembly
def render_frame(n):
    t = n / FPS
    if t < END_T:
        img = depth_ruler(footage(t), t) * VIGN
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





