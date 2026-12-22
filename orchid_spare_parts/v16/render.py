#!/usr/bin/env python3
"""Orchid Spare Parts - spot #15 "Angle" (full reel re-edit, people kept, no on-screen text).

Built around the part itself, an angle profile: section changes are an L-shaped wipe that
opens from the bottom-left corner like an angle bracket (red inner edges, the old shot drifting
away for parallax) and red angle marks that fold into the four corners; other cuts are a 45-degree
diagonal split whose two halves slide apart, a corner pivot sweep that rotates the next shot in
around the bottom-left corner with a ring of degree ticks, or a hard cut with a punch-in on the
beat. No labels, as asked. On the end card the logo rises and its red bar is drawn as an angle
that folds flat. 130 BPM future-garage score.
The whole reel is kept in order and in its original colour; only the source's own dips,
light-leak flashes and its old logo slate are dropped. Two long single takes are given an extra
cut on the beat. Each shot is retimed slightly to whole beats.
usage: render.py SOURCE.mp4 WORKDIR OUT_SILENT.mp4 LOGO_DIR [preview t,..]
"""
import math, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SRC, WORK, OUT, LOGO = sys.argv[1:5]
W, H, FPS = 1080, 1920, 30
SW, SH = 720, 1280
BEAT = 60 / 130
RED = np.array([196, 22, 28], np.float32) / 255
WHITE = np.array([0.97, 0.97, 0.96], np.float32)

# every shot of the reel, in order (source dips / flashes / old slate left out)
BOUNDS = [(0.00, 4.00), (4.30, 6.30), (6.60, 7.40), (7.80, 10.80), (10.80, 13.80), (14.40, 16.70),
          (16.70, 18.967), (18.967, 21.733), (21.733, 23.70), (24.00, 25.30), (25.75, 28.60),
          (28.60, 31.90), (32.29, 33.50)]
SECTIONS = {3, 9, 11}            # CAD -> machine, the part in the vise, the finished part in hand
TRANS_CYCLE = ["kick", "diag", "kick", "pivot"]
EXTRA = {0: 2, 6: 2}

SHOTS, t = [], 0.0
for i, (a, b) in enumerate(BOUNDS):
    a2, b2 = a + (0.04 if a > 0 else 0), b - 0.04
    beats = max(2, 2 * round((b2 - a2) / BEAT / 2)) + EXTRA.get(i, 0)
    sec = i in SECTIONS
    tr = "open" if i == 0 else ("angle" if sec else TRANS_CYCLE[i % 4])
    sgn = 1 if i % 2 == 0 else -1
    mode = i % 3
    if mode == 0:
        cam = dict(s=(1.05, 1.13), cx=(-10 * sgn, 10 * sgn), cy=(6, -6), r=(-0.6 * sgn, 0.4 * sgn), k=(0.02 * sgn, -0.01 * sgn))
    elif mode == 1:
        cam = dict(s=(1.12, 1.05), cx=(0, 0), cy=(-10, 10), r=(0.4 * sgn, -0.4 * sgn), kx=(0.02 * sgn, -0.015 * sgn))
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
TW = {"angle": 0.34, "diag": 0.26, "pivot": 0.30, "kick": 0.0, "open": 0.0}
XS = np.arange(W, dtype=np.float32)[None, :]
YS = np.arange(H, dtype=np.float32)[:, None]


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


def l_wipe(A, B, q, thick=8):
    """An L-shaped (angle profile) opening grows from the bottom-left corner until it covers the frame."""
    wa = lerp(0, W + 40, q)                      # vertical leg width (from the left)
    hb = lerp(0, H + 40, ease_in(q, 1.4))        # horizontal leg height (from the bottom)
    inL = np.maximum(np.clip(wa - XS + 0.5, 0, 1), np.clip(YS - (H - hb) + 0.5, 0, 1))
    out = A * (1 - inL[..., None]) + B * inL[..., None]
    # red inner edges of the angle + soft shadow cast onto the old shot
    ex = np.exp(-((XS - wa) / (thick / 2)) ** 2) * (YS < H - hb + thick)
    ey = np.exp(-((YS - (H - hb)) / (thick / 2)) ** 2) * (XS > wa - thick)
    edge = np.clip(ex + ey, 0, 1)[..., None] * (0 < q < 1)
    sh = (np.exp(-np.maximum(XS - wa, 0) / 40) * np.exp(-np.maximum((H - hb) - YS, 0) / 40))[..., None] * (1 - inL[..., None]) * 0.0
    shx = np.exp(-np.maximum(XS - wa, 0) / 45)[..., None] * (1 - inL[..., None]) * 0.35
    shy = np.exp(-np.maximum((H - hb) - YS, 0) / 45)[..., None] * (1 - inL[..., None]) * 0.35
    out = out * (1 - np.clip(shx + shy + sh, 0, 0.5))
    return out * (1 - edge) + RED * edge


def trans(tr, a, b, t, p):
    p = clamp(p)
    if tr == "angle":
        q = ease_io(p)
        A = frame_for(a, t, lerp(1.0, 1.06, q)); B = frame_for(b, t, lerp(1.08, 1.0, ease_out(p)))
        sh = int(60 * q)                           # old shot drifts up-right (parallax)
        A = np.roll(np.roll(A, -sh, 0), sh, 1)
        return l_wipe(A, B, q)
    if tr == "diag":  # 45-degree split; the halves slide apart along the cut, B pushes in behind
        q = ease_io(p)
        A = frame_for(a, t); B = frame_for(b, t, lerp(1.12, 1.0, q)) * lerp(0.6, 1, q)
        side = (XS - W / 2) - (YS - H / 2) * (W / H)      # sign: which half
        d = q * (W + H) * 0.55
        dx, dy = int(d * 0.6), int(d * 0.8)
        up = np.roll(np.roll(A, -dy, 0), -dx, 1); dn = np.roll(np.roll(A, dy, 0), dx, 1)
        # recompute masks for the moved halves
        side_up = (XS + dx - W / 2) - (YS + dy - H / 2) * (W / H)
        side_dn = (XS - dx - W / 2) - (YS - dy - H / 2) * (W / H)
        mu = np.clip(-side_up + 0.5, 0, 1)[..., None] * (YS < H - dy)[..., None] * (XS < W - dx)[..., None]
        md = np.clip(side_dn + 0.5, 0, 1)[..., None] * (YS >= dy)[..., None] * (XS >= dx)[..., None]
        out = B.copy()
        out = out * (1 - mu) + up * mu
        out = out * (1 - md) + dn * md
        e1 = np.exp(-(side_up / 3) ** 2)[..., None] * mu.max() * (q > 0.01)
        e2 = np.exp(-(side_dn / 3) ** 2)[..., None] * (q > 0.01)
        e = np.clip(e1 * (YS < H - dy)[..., None] + e2 * (YS >= dy)[..., None], 0, 1)
        return out * (1 - e) + RED * e
    if tr == "pivot":  # B rotates in around the bottom-left corner; a ring of degree ticks rides the edge
        q = ease_io(p)
        A = frame_for(a, t); B = frame_for(b, t)
        ang = math.radians(lerp(90, 0, q))         # B starts rotated 90 degrees away
        c, s = math.cos(ang), math.sin(ang)
        # output -> B source: rotate about the corner (0, H)
        x0, y0 = 0.0, float(H)
        coeffs = (c, -s, x0 - c * x0 + s * y0, s, c, y0 - s * x0 - c * y0)
        Bi = to_pil(B).transform((W, H), Image.AFFINE, coeffs, Image.BICUBIC)
        m = Image.new("L", (W, H), 255).transform((W, H), Image.AFFINE, coeffs, Image.BILINEAR)
        m = to_np(m)[..., None]
        out = A * (1 - 0.4 * q) * (1 - m) + to_np(Bi) * m
        # red leading edge of B (its rotated left side) and tick ring around the pivot
        th = np.arctan2(H - YS, XS + 1e-3)          # angle measured from the bottom edge, upward
        lead = math.radians(90) - ang               # B covers angles below "lead"... drawn as the rotated top-left edge
        r = np.sqrt(XS ** 2 + (H - YS) ** 2)
        edge_ang = math.pi / 2 - ang
        e = np.exp(-((th - edge_ang) * r / 3) ** 2) * (0 < q < 1)
        ring = (np.abs(r - 340) < 18) & (np.abs(((np.degrees(th) + 1.5) % 10) - 1.5) < 1.2) & (th <= edge_ang + 0.02)
        ring2 = np.exp(-((r - 340) / 1.5) ** 2) * (th <= edge_ang)
        k = (np.clip(e, 0, 1) + ring * 0.9 + ring2 * 0.6) * math.sin(math.pi * q)
        k = np.clip(k, 0, 1)[..., None]
        return out * (1 - k) + np.where(e[..., None] > 0.3, RED, WHITE) * k
    return frame_for(b, t)


def corner_marks(img, t):
    """Red angle marks fold into the four corners on each section hit, hold, then fold away."""
    for ti in HITS[:-1]:
        d = t - ti
        if not (0 <= d < 1.8): continue
        g = ease_out(d / 0.35, 4) * (1 - ease_in((d - 1.3) / 0.45, 2))
        if g < 0.01: continue
        L = int(110 * g); th = 7; pad = 46 + int(20 * (1 - g))
        for (x, y, sx, sy) in ((pad, pad, 1, 1), (W - pad, pad, -1, 1), (pad, H - pad, 1, -1), (W - pad, H - pad, -1, -1)):
            xs = sorted((x, x + sx * L)); ys = sorted((y, y + sy * L))
            yb = sorted((y, y + sy * th)); xb = sorted((x, x + sx * th))
            img[yb[0]:yb[1], xs[0]:xs[1]] = RED
            img[ys[0]:ys[1], xb[0]:xb[1]] = RED
    return img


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
    dark = blur(sharp, 44) * 0.17
    qw = ease_io(u / 0.7)
    img = l_wipe(sharp, dark, qw) if qw < 1 else dark
    L = logo()
    lh, lw = L["bar"].shape
    sc = 1.08 * lerp(1.0, 1.03, ease(u / 6))
    tw_, th_ = min(int(lw * sc), W - 40), int(lh * sc)
    ox, oy = (W - tw_) // 2, int(H * 0.47) - th_ // 2

    def up(a_):
        return to_np(to_pil(a_).resize((tw_, th_), Image.LANCZOS))
    mt = np.clip(up(L["orchid"]) + up(L["spare"]), 0, 1)
    mb = up(L["bar"])
    # letters rise out of a baseline mask, left to right
    cols = np.arange(tw_)
    rise = np.clip((u - 0.7 - cols / tw_ * 0.45) / 0.35, 0, 1); rise = 1 - (1 - rise) ** 4
    dy = ((1 - rise) * th_ * 0.7).astype(int)
    sh_m = np.zeros_like(mt)
    for c0 in range(0, tw_, 5):
        d_ = dy[c0]
        if d_ < th_: sh_m[d_:, c0:c0 + 5] = mt[:th_ - d_, c0:c0 + 5]
    a1 = (sh_m * (rise > 0)[None, :])[..., None]
    # bar: a red angle (vertical leg at its left end) folds flat as the bar grows to the right
    pb = ease_out((u - 1.5) / 0.55, 3)
    bys, bxs = np.nonzero(mb > 0.05)
    bx0, bx1, by0, by1 = bxs.min(), bxs.max() + 1, bys.min(), bys.max() + 1
    bxe = lerp(bx0, bx1, pb)
    a2 = (mb * (cols[None, :] < bxe))[..., None]
    gx = cols[None, :, None] + np.arange(th_)[:, None, None] * 0.6
    gl = np.exp(-((gx - lerp(-200, tw_ + 200, ease((u - 2.6) / 0.9))) / 45) ** 2) * 0.35
    reg = img[oy:oy + th_, ox:ox + tw_]
    shd = to_np(to_pil(np.clip(a1[..., 0] + a2[..., 0], 0, 1)).filter(ImageFilter.GaussianBlur(6)))[..., None]
    reg = reg * (1 - 0.5 * np.roll(shd, 6, 0))
    reg = reg * (1 - a1) + a1 * (WHITE + gl)
    reg = reg * (1 - a2) + a2 * (RED + gl * 0.5)
    img[oy:oy + th_, ox:ox + tw_] = reg
    if 0 < pb < 1:   # the vertical leg, rotating down to lie flat
        leg = (by1 - by0) * 3.2 * (1 - pb)
        x = ox + bx0; y = oy + by1
        ang = math.radians(90 * (1 - pb))
        for k in range(int(leg)):
            px = int(x + k * math.cos(ang)); py = int(y - (by1 - by0) - k * math.sin(ang))
            if 0 <= px < W - 8 and 0 <= py < H:
                img[py:py + (by1 - by0), px:px + 2] = RED
    img = corner_marks(img, t)
    return img * (1 - ease((u - (END_BEATS * BEAT - 0.6)) / 0.6))


# ----------------------------------------------------------------- assembly
def render_frame(n):
    t = n / FPS
    if t < END_T:
        img = corner_marks(footage(t), t) * VIGN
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


