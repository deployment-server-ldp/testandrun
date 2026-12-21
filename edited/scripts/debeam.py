"""Remove the blue floodlight streak without inpainting or generated pixels.

Row by row, the beam's extent is found from its blue surplus. Each pixel inside
it is multiplied by a smooth per-channel gain (<= 1: light is only removed) so
its low-frequency colour/brightness matches a straight blend of the scene just
left and right of the beam on that row. Fine detail (fabric weave, skin
texture, edges) is the original photo's own; only the smooth glow goes.
usage: debeam.py in out.png [centreline.npy]   (run twice; 2nd pass reuses centreline)
"""
import sys
import numpy as np, cv2

src, dst = sys.argv[1], sys.argv[2]
raw = cv2.imread(src, cv2.IMREAD_UNCHANGED)[..., ::-1]
a = raw.astype(np.float32) / (65535.0 if raw.dtype == np.uint16 else 255.0)
H, W = a.shape[:2]
lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4).astype(np.float32)
bex = lambda x: x[..., 2] - 0.5 * (x[..., 0] + x[..., 1])
lf = cv2.GaussianBlur(lin, (0, 0), 2)
ex = cv2.GaussianBlur(bex(lin), (0, 0), sigmaX=2, sigmaY=4)

# centreline
guide = lambda y: 1045 - 0.19 * max(y - 80, 0)
ys, xs, ws = [], [], []
for y in range(0, 700, 4):
    g = int(guide(y)); row = ex[y, g - 60:g + 60]
    if row.max() - np.median(row) > 0.05:
        ys.append(y); xs.append(g - 60 + row.argmax()); ws.append(row.max())
if len(sys.argv) > 3:          # second pass: reuse the first pass's centreline
    cx = np.load(sys.argv[3])
else:
    cx = np.polyval(np.polyfit(ys, xs, 3, w=np.sqrt(ws)), np.arange(H))
    np.save(dst + ".cx.npy", cx)

YEND, SEARCH, PAD, SAMP = 800, 45, 6, 6
left = np.full(H, -1.0); right = np.full(H, -1.0)
refL = np.zeros((H, 3), np.float32); refR = np.zeros((H, 3), np.float32)
for y in range(YEND):
    c = int(round(cx[y]))
    seg = ex[y, c - SEARCH:c + SEARCH + 1]
    pk = int(seg.argmax())
    base = 0.5 * (np.median(ex[y, c - SEARCH - 25:c - SEARCH]) + np.median(ex[y, c + SEARCH:c + SEARCH + 25]))
    height = seg[pk] - base
    if height < 0.004:
        continue
    thr = base + 0.15 * height
    l = pk
    while l > 0 and seg[l - 1] > thr: l -= 1
    r = pk
    while r < len(seg) - 1 and seg[r + 1] > thr: r += 1
    l = c - SEARCH + l - PAD; r = c - SEARCH + r + PAD
    left[y], right[y] = l, r
    refL[y] = lf[y, l - SAMP:l].mean(0); refR[y] = lf[y, r + 1:r + 1 + SAMP].mean(0)
valid = (left >= 0).astype(np.float32)

def vsmooth(v, s=3):
    """Masked Gaussian smoothing along rows (ignores rows with no beam)."""
    v2 = v.reshape(H, -1).astype(np.float32)
    g = lambda z: cv2.GaussianBlur(z, (1, 0), sigmaX=0.1, sigmaY=s)
    num = np.stack([g((v2[:, i] * valid).reshape(-1, 1).copy()).ravel() for i in range(v2.shape[1])], 1)
    den = g(valid.reshape(-1, 1).copy()).ravel()[:, None]
    out = num / np.maximum(den, 1e-4)
    return out.ravel() if v.ndim == 1 else out
Ls, Rs = vsmooth(left), vsmooth(right)
rL, rR = vsmooth(refL), vsmooth(refR)

w = np.zeros((H, W), np.float32)
gain = np.ones((H, W, 3), np.float32)
for y in range(YEND):
    if not valid[max(0, y - 2):y + 3].any():
        continue
    l, r = int(round(Ls[y])), int(round(Rs[y]))
    if r - l < 4: continue
    xs_ = np.arange(l, r + 1)
    t = ((xs_ - l) / (r - l))[:, None]
    ref = rL[y] * (1 - t) + rR[y] * t
    gain[y, xs_] = np.clip(ref / np.maximum(lf[y, xs_], 1e-4), 0.05, 1.0)
    w[y, xs_] = np.clip(np.minimum(xs_ - l, r - xs_) / 4.0, 0, 1)
w *= np.clip((YEND - np.arange(H)) / 150, 0, 1)[:, None]
gain = cv2.GaussianBlur(gain, (0, 0), sigmaX=1.5, sigmaY=3)
w = cv2.GaussianBlur(w, (0, 0), 1.5)
out_lin = lin * (1 - w[..., None] + w[..., None] * gain)

# keep the floodlight itself (light source) intact
src_mask = np.zeros((H, W), np.float32)
cv2.rectangle(src_mask, (985, 0), (1110, 62), 1, -1)
src_mask = cv2.GaussianBlur(src_mask, (0, 0), 6)[..., None]
out_lin = out_lin * (1 - src_mask) + lin * src_mask

out = np.where(out_lin <= 0.0031308, out_lin * 12.92, 1.055 * np.clip(out_lin, 0, 1) ** (1 / 2.4) - 0.055)
cv2.imwrite(dst, (np.clip(out, 0, 1) * 65535 + 0.5).astype(np.uint16)[..., ::-1])
cv2.imwrite(dst + ".mask.png", (w * 255).astype(np.uint8))
for y in (100, 200, 250, 300, 400, 500, 600, 700):
    print("row", y, "beam x", int(Ls[y]), "-", int(Rs[y]))
