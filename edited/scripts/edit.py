"""Global photographic edit: WB, exposure, Smart-HDR-style tone mapping,
gentle local contrast, chroma-only noise reduction, fine sharpening.
No generative steps, no face/skin-specific processing."""
import sys, io
import numpy as np, cv2
from PIL import Image

src, dst = sys.argv[1], sys.argv[2]
icc_src = sys.argv[3] if len(sys.argv) > 3 else src
icc = Image.open(icc_src).info.get("icc_profile")
raw = cv2.imread(src, cv2.IMREAD_UNCHANGED)[..., ::-1]
a = raw.astype(np.float32) / (65535.0 if raw.dtype == np.uint16 else 255.0)

def to_lin(x): return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
def to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)

lin = to_lin(a)

# 1. White balance: partial grey-world on midtones (keep some evening warmth)
Y = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
mid = (Y > 0.03) & (Y < 0.6)
m = lin[mid].mean(0)
gains = (m.mean() / m) ** 0.45          # 45% of full correction
gains /= gains[1]
lin *= gains

# 2. Exposure lift
lin *= 1.12

# 3. Local tone mapping on log luminance (base/detail split, edge-aware)
Y = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
L = np.log2(Y + 1e-4).astype(np.float32)
base = cv2.ximgproc.guidedFilter(L, L, 40, 0.5) if hasattr(cv2, "ximgproc") else \
       cv2.bilateralFilter(L, 0, 0.8, 30)
detail = L - base
# compress base around a mid anchor: lifts shadows, holds highlights
anchor = np.percentile(base, 60)
base_c = anchor + (base - anchor) * 0.80
# extra soft shadow lift, highlight roll-off
base_c += 0.35 * np.clip((anchor - 2.5 - base_c) / 3.0, 0, 1)
newL = base_c + detail * 1.10           # gentle clarity
Yn = 2 ** newL
ratio = (Yn / (Y + 1e-4))[..., None]
lin = lin * ratio

# highlight shoulder (protect lights/white clothes)
def shoulder(x, k=0.85):
    return np.where(x < k, x, k + (1 - k) * (1 - np.exp(-(x - k) / (1 - k))))
peak = lin.max(2, keepdims=True)
lin = lin * (shoulder(peak) / np.maximum(peak, 1e-6))

out = to_srgb(lin)

# 4. Gentle S-curve contrast in display space
out = out + 0.09 * (out - 0.5) * (1 - np.abs(2 * out - 1))
out = np.clip(out, 0, 1)

# 5. Vibrance (protect already-saturated & skin hue range)
hsv = cv2.cvtColor(out.astype(np.float32), cv2.COLOR_RGB2HSV)
h, s = hsv[..., 0], hsv[..., 1]
skin = np.exp(-((h - 22) / 18) ** 2)    # orange/skin hues get less boost
boost = 1 + 0.12 * (1 - s) * (1 - 0.7 * skin)
gray = out.mean(2, keepdims=True)
s_ratio = boost[..., None]
out = np.clip(gray + (out - gray) * s_ratio, 0, 1)

# 6. Chroma-only noise reduction (no luma smoothing -> skin texture untouched)
ycc = cv2.cvtColor((out * 65535).astype(np.uint16), cv2.COLOR_RGB2YCrCb).astype(np.float32)
for c in (1, 2):
    ycc[..., c] = cv2.bilateralFilter(ycc[..., c], 7, 900, 5)
out = cv2.cvtColor(np.clip(ycc, 0, 65535).astype(np.uint16), cv2.COLOR_YCrCb2RGB).astype(np.float32) / 65535

# 7. Fine, low-amount luma sharpening with threshold (avoids amplifying noise)
ycc = cv2.cvtColor(out, cv2.COLOR_RGB2YCrCb)
Yc = ycc[..., 0]
blur = cv2.GaussianBlur(Yc, (0, 0), 0.9)
hp = Yc - blur
hp = np.where(np.abs(hp) > 0.008, hp, 0)
ycc[..., 0] = np.clip(Yc + 0.45 * hp, 0, 1)
out = np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0, 1)

res = Image.fromarray((out * 255 + 0.5).astype(np.uint8))
res.save(dst, quality=97, subsampling=0, icc_profile=icc)
print("WB gains", gains)
