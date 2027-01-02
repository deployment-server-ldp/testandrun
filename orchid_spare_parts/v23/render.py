#!/usr/bin/env python3
"""Orchid Spare Parts - YouTube film #1 "Doors" (16:9, full video re-edit, people kept).

Made for YouTube, not a reel: 1920x1080 landscape. Each process chapter opens the way a CNC
machine opens, through its double doors: the frame splits down the middle and both halves swing
away in 3D on their outer hinges, each with a red inner edge, while the next process pushes in
behind them. A process rail runs along the bottom while a chapter title is up: ten nodes, one per
process, with a red marker that slides to the new node and fills the rail behind it. Chapter
titles are one or two words, built letter by letter out of a mask line beside a red bar, held,
then lifted out. Other cuts are a glide (the new shot slides in over the old one, which drifts
more slowly behind it) or a hard cut with a punch-in on the beat. At the end the doors open onto
a dark card with the real logo. 128 BPM progressive-house score.
The whole video is kept in order and in its original colour; only its dips to black and its old
logo slate are dropped. Each shot is retimed slightly to whole beats.
usage: render.py SOURCE_1080p.mp4 WORKDIR OUT_SILENT.mp4 LOGO_DIR [preview t,..]
"""
import math, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SRC, WORK, OUT, LOGO = sys.argv[1:5]
W, H, FPS = 1920, 1080, 30
SW, SH = 1920, 1080
BEAT = 60 / 128
RED = np.array([196, 22, 28], np.float32) / 255
WHITE = np.array([0.97, 0.97, 0.96], np.float32)
FONT = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"

# every shot of the video, in order (dips to black and the old slate left out)
BOUNDS = [(0, 3.65), (4.08, 6.35), (6.78, 9.45), (10.05, 12.75), (12.85, 15.93), (15.98, 19.03), (19.08, 22.10),
          (22.15, 25.26), (25.32, 28.28), (28.82, 31.38), (31.97, 34.52), (35.07, 37.63), (38.17, 41.00),
          (41.05, 43.92), (44.47, 47.08), (47.62, 50.56), (50.60, 53.53), (53.57, 56.68), (56.72, 59.90),
          (59.95, 63.03), (63.07, 66.0)]
BEATS = [7, 5, 6, 6, 6, 6, 6, 6, 6, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6]
# process chapters: first shot -> title
CHAPTERS = {0: "CNC FACILITY", 2: "CAD DESIGN", 4: "CNC MILLING", 8: "WORK CLAMPING", 11: "SLOT MILLING",
            13: "TOOL CHANGE", 14: "PROFILE MILLING", 17: "CNC TURNING", 18: "FINISH MILLING", 19: "GEAR HOBBING"}
SECTIONS = set(CHAPTERS) - {0}
TRANS_CYCLE = ["kick", "glide"]

SHOTS, t = [], 0.0
for i, (a, b) in enumerate(BOUNDS):
    a2, b2 = a + (0.04 if a > 0 else 0), b - 0.04
    beats = BEATS[i]
    sec = i in SECTIONS
    tr = "open" if i == 0 else ("doors" if sec else TRANS_CYCLE[i % 2])
    sgn = 1 if i % 2 == 0 else -1
    mode = i % 3
    if mode == 0:
        cam = dict(s=(1.04, 1.10), cx=(-18 * sgn, 18 * sgn), cy=(4, -4), r=(-0.3 * sgn, 0.3 * sgn), k=(0.015 * sgn, -0.01 * sgn))
    elif mode == 1:
        cam = dict(s=(1.09, 1.04), cx=(0, 0), cy=(-10, 10), r=(0.3 * sgn, -0.2 * sgn), kx=(0.015 * sgn, -0.01 * sgn))
    else:
        cam = dict(s=(1.06, 1.09), cx=(26 * sgn, -26 * sgn), cy=(0, 0), r=(0.15 * sgn, -0.2 * sgn), k=(-0.02 * sgn, 0.015 * sgn))
    SHOTS.append(dict(t=(t, t + beats * BEAT), src=(a2, b2), tr=tr, sec=sec, cam=cam, beats=beats))
    t += beats * BEAT
END_T = t
END_BEATS = 12
DUR = END_T + END_BEATS * BEAT
NF = int(round(DUR * FPS))
HITS = [s["t"][0] for s in SHOTS if s["sec"]] + [END_T]
CH_LIST = sorted(CHAPTERS)
CH_T = [SHOTS[i]["t"][0] for i in CH_LIST]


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
TW = {"doors": 0.45, "glide": 0.26, "kick": 0.0, "open": 0.0}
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
    if tr == "open": img = img * ease(d / 0.5)
    return img


def persp_coeffs(dst, sw, sh):
    src = [(0, 0), (sw, 0), (sw, sh), (0, sh)]
    M = []; v = []
    for (x, y), (u, w_) in zip(dst, src):
        M.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); v.append(u)
        M.append([0, 0, 0, x, y, 1, -w_ * x, -w_ * y]); v.append(w_)
    return np.linalg.solve(np.array(M, float), np.array(v, float)).tolist()


_ONES = {}


def doors(A, B, p):
    """A splits down the middle; both halves swing away from the camera on their outer hinges."""
    e = ease_in(clamp(p / 0.9), 2.0)
    if e >= 0.999: return B
    ang = e * math.pi / 2
    hw = W // 2
    depth = math.sin(ang)
    xin = hw * math.cos(ang) * (1 - 0.15 * depth)        # inner edge comes toward the hinge
    dy = H * 0.16 * depth                                  # and shrinks as it recedes
    back = B * (0.55 + 0.45 * ease(p))
    out = back.copy()
    Ai = to_pil(A)
    for side in (0, 1):
        half = Ai.crop((0, 0, hw, H)) if side == 0 else Ai.crop((hw, 0, W, H))
        if side == 0:
            dst = [(0, 0), (xin, dy), (xin, H - dy), (0, H)]
        else:
            dst = [(W - xin, dy), (W, 0), (W, H), (W - xin, H - dy)]
        c = persp_coeffs(dst, hw, H)
        im = to_np(half.transform((W, H), Image.PERSPECTIVE, c, Image.BICUBIC))
        if hw not in _ONES: _ONES[hw] = Image.new("L", (hw, H), 255)
        mk = to_np(_ONES[hw].transform((W, H), Image.PERSPECTIVE, c, Image.BILINEAR))[..., None]
        shade = 1 - 0.5 * depth
        out = out * (1 - mk) + im * shade * mk
        # red inner edge
        xe = xin if side == 0 else W - xin
        edge = np.clip(1 - np.abs(XS - xe) / 2.5, 0, 1)[..., None] * (YS >= dy - 1)[..., None] * (YS <= H - dy + 1)[..., None]
        out = out * (1 - edge) + RED * edge
    return out


def glide(A, B, p):
    q = ease_io(p)
    xb = int((1 - q) * W)
    out = np.roll(A, -int(q * W * 0.35), axis=1) * (1 - 0.45 * q)
    if xb < W:
        out[:, xb:] = B[:, :W - xb]
        if xb > 0:
            s0 = max(xb - 60, 0)
            out[:, s0:xb] *= np.linspace(1, 0.55, xb - s0)[None, :, None]
            out[:, xb:xb + 3] = RED
    return out


def trans(tr, a, b, t, p):
    p = clamp(p)
    if tr == "doors":
        A = frame_for(a, t); B = frame_for(b, t, lerp(1.08, 1.0, ease_out(p)))
        return doors(A, B, p)
    if tr == "glide":
        A = frame_for(a, t); B = frame_for(b, t, lerp(1.05, 1.0, ease_out(p)))
        return glide(A, B, p)
    return frame_for(b, t)


# ----------------------------------------------------------------- chapter titles + process rail
FS = 88
_font = ImageFont.truetype(FONT, FS)
_glyphs = {}
TX, TBASE = 118, H - 178
RAIL_Y, RX0, RX1 = H - 92, 118, W - 118
GRAD = np.clip(1 - np.sqrt(((XS - 0) / (W * 0.62)) ** 2 + ((YS - H) / (H * 0.62)) ** 2), 0, 1)[..., None] ** 1.5


def glyph(ch):
    if ch not in _glyphs:
        bb = _font.getbbox(ch)
        w_ = max(bb[2], 1) + 6
        im = Image.new("L", (w_, FS + 30), 0)
        ImageDraw.Draw(im).text((0, 0), ch, font=_font, fill=255)
        _glyphs[ch] = (to_np(im), _font.getlength(ch))
    return _glyphs[ch]


def paint(img, mask, x, y, col, a=1.0):
    h_, w_ = mask.shape
    x0, y0 = max(x, 0), max(y, 0); x1, y1 = min(x + w_, W), min(y + h_, H)
    if x1 <= x0 or y1 <= y0: return
    m = mask[y0 - y:y1 - y, x0 - x:x1 - x, None] * a
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - m) + col * m


def captions(img, t):
    k = max([j for j, ct in enumerate(CH_T) if ct <= t + 1e-6], default=None)
    if k is None: return img
    u = t - CH_T[k] - (0.25 if k else 0.5)
    nxt = CH_T[k + 1] if k + 1 < len(CH_T) else END_T
    hold = min(3.6, nxt - CH_T[k] - 1.2)
    if u < 0 or u > hold + 0.9: return img
    word = CHAPTERS[CH_LIST[k]]
    vis = ease(u / 0.35) * (1 - ease((u - hold - 0.45) / 0.45))
    img = img * (1 - 0.42 * GRAD * vis)
    # red bar grows first
    bh = int(FS * 0.78 * ease_out(u / 0.3, 3) * (1 - ease((u - hold - 0.35) / 0.3)))
    if bh > 0:
        img[TBASE - bh:TBASE, TX:TX + 9] = RED
    # letters rise out of the mask line, staggered, and lift out the same way
    x = TX + 30
    top_clip = TBASE - int(FS * 1.02)
    for i, ch in enumerate(word):
        if ch == " ":
            x += int(FS * 0.28); continue
        g, adv = glyph(ch)
        qi = ease_out((u - 0.18 - i * 0.032) / 0.42, 3)
        qo = ease_in((u - hold - i * 0.02) / 0.38, 3)
        off = int((1 - qi) * FS * 1.05) - int(qo * FS * 1.05)
        gy = TBASE - int(FS * 0.93) + off
        gh = g.shape[0]
        # clip to the band between top_clip and the baseline
        m = g.copy()
        ys = np.arange(gh)[:, None] + gy
        m = m * ((ys >= top_clip) & (ys <= TBASE + 4))
        paint(img, m, x, gy, WHITE, 1.0)
        x += int(adv) + 4
    # process rail
    ra = vis
    if ra > 0.01:
        n = len(CH_T)
        nodes = [int(lerp(RX0, RX1, j / (n - 1))) for j in range(n)]
        mpos = lerp(nodes[max(k - 1, 0)], nodes[k], ease_io((u + 0.25) / 0.75)) if k else nodes[0]
        img[RAIL_Y:RAIL_Y + 2, RX0:RX1] = img[RAIL_Y:RAIL_Y + 2, RX0:RX1] * (1 - 0.5 * ra) + WHITE * 0.5 * ra
        img[RAIL_Y - 1:RAIL_Y + 3, RX0:int(mpos)] = img[RAIL_Y - 1:RAIL_Y + 3, RX0:int(mpos)] * (1 - ra) + RED * ra
        for j, nx in enumerate(nodes):
            col = RED if nx <= mpos + 1 else WHITE
            aa = ra * (1 if nx <= mpos + 1 else 0.6)
            img[RAIL_Y - 7:RAIL_Y + 9, nx - 1:nx + 2] = img[RAIL_Y - 7:RAIL_Y + 9, nx - 1:nx + 2] * (1 - aa) + col * aa
        mx = int(mpos)
        img[RAIL_Y - 7:RAIL_Y + 9, mx - 8:mx + 8] = img[RAIL_Y - 7:RAIL_Y + 9, mx - 8:mx + 8] * (1 - ra) + RED * ra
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






def logo_card(u, bg):
    L = logo()
    lh, lw = L["bar"].shape
    sc = 1.0 * lerp(1.0, 1.03, ease(u / 6))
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
    q = quad(lerp(1.10, 1.16, clamp(u / 5)), 0, 0, lerp(-0.2, 0.2, clamp(u / 5)), 0.015, 0)
    sharp = to_np(Image.fromarray(fr).transform((W, H), Image.QUAD, [c for pt in q for c in pt], Image.BICUBIC))
    bg = blur(sharp, 44) * 0.16
    card = logo_card(u - 0.5, bg)
    if u < 0.9:                                     # the doors open onto the logo card
        return doors(sharp, card, u / 0.9)
    return card * (1 - ease((u - (END_BEATS * BEAT - 0.6)) / 0.6))


# ----------------------------------------------------------------- assembly
def render_frame(n):
    t = n / FPS
    if t < END_T:
        img = captions(footage(t), t) * VIGN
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





