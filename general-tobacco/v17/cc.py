"""Per-shot corrective colour (not a grade): neutral white balance measured on near-grey pixels (partial, clamped),
black/white points and a gentle exposure gamma so all shots sit at a consistent level.  One set per shot, so no
flicker.  usage: python3 cc.py WORK_DIR [shot ...]  -> WORK_DIR/cc.json"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

work = sys.argv[1]
path = os.path.join(work, "cc.json")
cc = json.load(open(path)) if os.path.exists(path) else {}
names = sys.argv[2:] or sorted(os.listdir(os.path.join(work, "shots")))
for name in names:
    fs = sorted(glob.glob(os.path.join(work, "shots", name, "*.png")))
    if not fs:
        continue
    px = np.concatenate([np.asarray(Image.open(f).convert("RGB").resize((270, 480)), np.float32).reshape(-1, 3) / 255
                         for f in fs[:: max(1, len(fs) // 8)]])
    mx, mn = px.max(1), px.min(1)
    sat = (mx - mn) / (mx + 1e-4)
    lum = px @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    grey = px[(sat < 0.16) & (lum > 0.25) & (lum < 0.93)]
    gain = [1.0, 1.0, 1.0]
    if len(grey) > 100000:                         # too few neutral pixels: leave the balance alone
        m = grey.mean(0)
        g = m.mean() / m
        g = 1 + 0.6 * (g - 1)                       # partial: remove a cast, keep the room's character
        g = np.clip(g, 0.94, 1.06)
        g = g / (g @ np.array([0.2126, 0.7152, 0.0722]))   # keep luminance
        gain = [round(float(v), 4) for v in g]
    lum2 = (px * gain) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    lo, hi = np.percentile(lum2, 0.3), np.percentile(lum2, 99.7)
    black = float(np.clip(lo - 0.02, 0, 0.04))      # tighten milky blacks a touch
    white = float(np.clip(hi + 0.02, 0.90, 1.0))    # lift dull highlights a touch
    med = (np.median(lum2) - black) / (white - black)
    gamma = float(np.clip(np.log(0.47) / np.log(max(med, 1e-3)), 0.90, 1.10)) if 0 < med < 1 else 1.0
    gamma = 1 + 0.5 * (gamma - 1)
    cc[name] = dict(gain=gain, black=round(black, 4), white=round(white, 4), gamma=round(gamma, 4))
    print(f"{name:10s} grey={len(grey):6d} gain={gain} black={black:.3f} white={white:.3f} median={med:.2f} gamma={gamma:.3f}")
json.dump(cc, open(path, "w"), indent=1)
