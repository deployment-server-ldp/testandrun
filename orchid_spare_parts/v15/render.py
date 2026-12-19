#!/usr/bin/env python3
"""Orchid Spare Parts - spot #14 "Wrap" (full reel re-edit, people kept, no on-screen text).

A packing film: the main section changes are a clear stretch-film sheet that sweeps across
the frame (glossy sheen, a bright leading edge that refracts the picture, wrinkles that settle)
and leaves the next shot sealed behind it; other cuts are a box flap folding shut in 3D, a
parcel-drop (the next shot lands from above with a soft bounce and shadow), or a hard cut with
a punch-in on the beat. No labels, as asked. The end card is wrapped by the film, the real logo
settles in under a sheen and its red bar is pulled across like packing tape.
100 BPM, 3/4 cinematic score. The whole reel is kept in order and in its original colour;
only the source's old logo slate is dropped. Each shot is retimed slightly to whole beats.
usage: render.py SOURCE.mp4 WORKDIR OUT_SILENT.mp4 LOGO_DIR [preview t,..]
"""
import math, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SRC, WORK, OUT, LOGO = sys.argv[1:5]
W, H, FPS = 1080, 1920, 30
SW, SH = 720, 1280
BEAT = 60 / 100
RED = np.array([196, 22, 28], np.float32) / 255
WHITE = np.array([0.97, 0.97, 0.96], np.float32)

# every shot of the reel, in order (source scene boundaries; old slate left out)
BOUNDS = [(0.00, 2.536), (2.569, 5.105), (5.105, 6.940), (6.940, 8.842), (8.909, 10.444), (10.511, 12.112),
          (12.112, 13.914), (13.914, 15.883), (15.883, 17.451), (17.451, 19.319), (19.319, 21.021),
          (21.021, 22.790), (22.790, 24.358), (24.358, 26.393), (26.393, 27.895), (27.895, 29.863),
          (29.897, 31.900)]
SECTIONS = {2, 9, 13, 15}        # wrapping starts, into the trolley, onto the rack, the packed rack
TRANS_CYCLE = ["kick", "fold", "kick", "drop"]
EXTRA = {}

SHOTS, t = [], 0.0
for i, (a, b) in enumerate(BOUNDS):
    a2, b2 = a + (0.04 if a > 0 else 0), b - 0.04
    beats = 3 + EXTRA.get(i, 0)  # one 3/4 bar per shot
    sec = i in SECTIONS
    tr = "open" if i == 0 else ("wrap" if sec else TRANS_CYCLE[i % 4])
    sgn = 1 if i % 2 == 0 else -1
    mode = i % 3
    if mode == 0:
        cam = dict(s=(1.04, 1.12), cx=(-8 * sgn, 8 * sgn), cy=(0, 0), r=(-0.5 * sgn, 0.3 * sgn), k=(0.025 * sgn, -0.01 * sgn))
    elif mode == 1:
        cam = dict(s=(1.12, 1.05), cx=(0, 0), cy=(8, -8), r=(0.3 * sgn, -0.4 * sgn), kx=(0.02 * sgn, -0.015 * sgn))
    else:
        cam = dict(s=(1.08, 1.10), cx=(16 * sgn, -16 * sgn), cy=(0, 0), r=(0.2 * sgn, -0.3 * sgn), k=(-0.03 * sgn, 0.02 * sgn))
    SHOTS.append(dict(t=(t, t + beats * BEAT), src=(a2, b2), tr=tr, sec=sec, cam=cam, beats=beats))
    t += beats * BEAT
END_T = t
END_BEATS = 9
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
TW = {"wrap": 0.36, "fold": 0.28, "drop": 0.24, "kick": 0.0, "open": 0.0}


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
    # after a wrap, a faint film sheen lingers on the new shot and fades out
    if SHOTS[idx]["tr"] == "wrap" and d < 0.9:
        img = sheen(img, 1.0, 0.10 * (1 - ease(d / 0.9)), d)
    return img


XS = np.arange(W, dtype=np.float32)[None, :]
YS = np.arange(H, dtype=np.float32)[:, None]
CURVE = 50 * np.sin(np.pi * YS / H)                     # the film's leading edge bows slightly


def sheen(img, cover, amt, ph):
    """Glossy diagonal highlights of clear film over img (cover = 0..1 mask)."""
    g = (XS * 0.55 + YS * 0.45)
    s = (np.exp(-((g - (300 + ph * 900) % 1900) / 70) ** 2) * 1.0 + np.exp(-((g - (1100 + ph * 700) % 1900) / 30) ** 2) * 0.7
         + 0.25 * (0.5 + 0.5 * np.sin(g * 0.012 + ph * 3)))
    k = (s * amt * cover)
    k = k[..., None] if np.ndim(k) == 2 else k
    return img * (1 - k) + WHITE * k


def film_wipe(A, B, q, ph):
    """A clear film sheet pulled left -> right over the frame; B is seen through it behind the edge."""
    ex = lerp(-160, W + 160, q) + CURVE
    behind = np.clip(ex - XS + 0.5, 0, 1)                 # covered area
    dist = np.maximum(ex - XS, 0)
    fresh = np.exp(-dist / 260)                           # wrinkles and gloss strongest near the edge
    # wrinkles: small horizontal displacement of B that settles behind the edge
    dx = (7 * np.sin(YS * 0.045 + XS * 0.012 + ph * 6) + 4 * np.sin(YS * 0.11 - XS * 0.02)) * fresh
    xi = np.clip((XS + dx).astype(np.int32), 0, W - 1)
    Bw = B[np.broadcast_to(np.arange(H)[:, None], (H, W)), np.broadcast_to(xi, (H, W))]
    # refraction band just ahead of the edge: A is pushed sideways
    near = np.exp(-((XS - ex) / 26) ** 2)
    xa = np.clip((XS - 18 * near).astype(np.int32), 0, W - 1)
    Ar = A[np.broadcast_to(np.arange(H)[:, None], (H, W)), np.broadcast_to(xa, (H, W))]
    out = Ar * (1 - behind[..., None]) + Bw * behind[..., None]
    out = sheen(out, behind, 0.10 + 0.22 * fresh, ph)
    lip = np.exp(-((XS - ex) / 3.0) ** 2)[..., None] * 0.85
    shade = np.exp(-np.maximum(XS - ex, 0) / 30)[..., None] * (1 - behind[..., None]) * 0.3
    out = out * (1 - shade)
    return out * (1 - lip) + WHITE * lip

def persp_coeffs(dst, src):
    A_, b_ = [], []
    for (x, y), (u, v) in zip(dst, src):
        A_.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b_.append(u)
        A_.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b_.append(v)
    return np.linalg.solve(np.array(A_, np.float64), np.array(b_, np.float64)).tolist()


WHITE_L = Image.new("L", (W, H), 255)



WHITE_L = Image.new("L", (W, H), 255)


def trans(tr, a, b, t, p):
    p = clamp(p)
    if tr == "wrap":
        q = ease_io(p)
        A = frame_for(a, t, lerp(1.0, 1.04, q)); B = frame_for(b, t, lerp(1.07, 1.0, ease_out(p)))
        return film_wipe(A, B, q, p)
    if tr == "fold":  # A folds shut like a box flap, hinged at the bottom edge, falling away from camera
        q = ease_io(p)
        A = frame_for(a, t); B = frame_for(b, t, lerp(1.10, 1.0, q)) * lerp(0.6, 1, q)
        th = math.radians(95 * q); f = 2.2 * H
        if th >= math.radians(89): return B
        yt = H / 2 - H * math.cos(th); zt = H * math.sin(th)
        corners = [(-W / 2, yt, zt), (W / 2, yt, zt), (W / 2, H / 2, 0), (-W / 2, H / 2, 0)]
        pts = [(W / 2 + x * f / (f + z), H / 2 + y * f / (f + z)) for x, y, z in corners]
        co = persp_coeffs(pts, [(0, 0), (W, 0), (W, H), (0, H)])
        Ai = to_np(to_pil(A).transform((W, H), Image.PERSPECTIVE, co, Image.BICUBIC)) * (1 - 0.55 * q)
        m = to_np(WHITE_L.transform((W, H), Image.PERSPECTIVE, co, Image.BILINEAR))[..., None]
        out = B * (1 - m) + Ai * m
        ye = int(pts[0][1])
        if 2 < ye < H - 3: out[ye - 2:ye + 1] = RED
        return out
    if tr == "drop":  # B lands from above with a soft bounce; A sinks back and dims
        A = frame_for(a, t, lerp(1.0, 0.94, ease(p))) * lerp(1.0, 0.45, ease(p))
        B = frame_for(b, t)
        x = clamp(p)
        y = (1 - x) ** 2 if x < 0.75 else 0.03 * math.sin((x - 0.75) / 0.25 * math.pi)  # drop then tiny rebound
        oy = int(-H * y)
        out = A.copy()
        if oy > -H:
            out[max(oy, 0):H + min(oy, 0) if oy < 0 else H] = B[max(-oy, 0):H - max(oy, 0)]
            if oy < 0:
                e = H + oy
                out[e:min(e + 60, H)] *= np.linspace(0.5, 1, min(e + 60, H) - e)[:, None, None]
        return out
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
    dark = blur(sharp, 44) * 0.17
    qw = ease_io(u / 0.7)
    img = film_wipe(sharp, dark, qw, u) if qw < 1 else sheen(dark, 1.0, 0.05, u)
    L = logo()
    lh, lw = L["bar"].shape
    sc = lerp(1.04, 1.0, ease_out((u - 0.6) / 1.2)) * 1.08
    tw_, th_ = min(int(lw * sc), W - 40), int(lh * sc)
    ox, oy = (W - tw_) // 2, int(H * 0.47) - th_ // 2

    def up(a_):
        return to_np(to_pil(a_).resize((tw_, th_), Image.LANCZOS))
    al = ease_out((u - 0.6) / 0.6, 2)
    mt = np.clip(up(L["orchid"]) + up(L["spare"]), 0, 1) * al
    if al < 1:  # settles from soft to sharp
        mt = to_np(to_pil(mt).filter(ImageFilter.GaussianBlur((1 - al) * 6)))
    mb = up(L["bar"])
    # bar pulled across like packing tape, left to right, with a slanted torn end
    pb = ease_out((u - 1.3) / 0.5, 3)
    cols = np.arange(tw_, dtype=np.float32)[None, :]; rows_ = np.arange(th_, dtype=np.float32)[:, None]
    bx0 = np.nonzero(mb.max(0) > 0.05)[0][0]; bx1 = np.nonzero(mb.max(0) > 0.05)[0][-1]
    bxe = lerp(bx0 - 10, bx1 + 20, pb)
    tear = 4 * np.sin(rows_ * 1.7)
    edge = np.clip(bxe + tear - cols + 0.5, 0, 1)
    a2 = (mb * edge)[..., None]; a1 = mt[..., None]
    gx = cols[..., None] + rows_[..., None] * 0.6
    gl = np.exp(-((gx - lerp(-200, tw_ + 200, ease((u - 2.3) / 1.0))) / 45) ** 2) * 0.35
    reg = img[oy:oy + th_, ox:ox + tw_]
    sh = to_np(to_pil(np.clip(a1[..., 0] + a2[..., 0], 0, 1)).filter(ImageFilter.GaussianBlur(6)))[..., None]
    reg = reg * (1 - 0.5 * np.roll(sh, 6, 0))
    reg = reg * (1 - a1) + a1 * (WHITE + gl)
    reg = reg * (1 - a2) + a2 * (RED + gl * 0.5)
    img[oy:oy + th_, ox:ox + tw_] = reg
    return img * (1 - ease((u - (END_BEATS * BEAT - 0.6)) / 0.6))


# ----------------------------------------------------------------- assembly
def render_frame(n):
    t = n / FPS
    if t < END_T:
        img = footage(t) * VIGN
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

