#!/usr/bin/env python3
"""Rebuild the small Orchid logo PNG as crisp, large layers (red bar / ORCHID / Spare Parts).
usage: prep_logo.py logo.png OUTDIR TARGET_WIDTH"""
import sys, os
import numpy as np
from PIL import Image
src, out, tw = sys.argv[1], sys.argv[2], int(sys.argv[3])
a = np.asarray(Image.open(src).convert("RGB")).astype(np.float32) / 255
lum = a.mean(2)
cover = np.clip((1 - lum) / 0.95, 0, 1)                       # ink coverage
redness = np.clip((a[..., 0] - a[..., 1]) / 0.6, 0, 1)
red_cov = np.where(redness > 0.25, cover, 0)
dark_cov = np.where(redness > 0.25, 0, cover)
ys, xs = np.where(cover > 0.08)
x0, x1, y0, y1 = xs.min() - 2, xs.max() + 3, ys.min() - 2, ys.max() + 3
# split ORCHID / Spare Parts at the widest empty column gap after the big word
# ORCHID is taller than "Spare Parts": split after the last column with ink in its top rows
dys, dxs = np.where(dark_cov > 0.3)
top = dys.min()
tall = np.where((dark_cov[top:top + 4] > 0.3).any(0))[0]
split = tall.max()
while (dark_cov[:, split] > 0.05).any():
    split += 1
SC = 12
def crisp(cov, thr):
    im = Image.fromarray((cov[y0:y1, x0:x1] * 255).astype(np.uint8))
    big = np.asarray(im.resize(((x1 - x0) * SC, (y1 - y0) * SC), Image.BICUBIC)).astype(np.float32) / 255
    e = np.clip((big - thr + 0.06) / 0.12, 0, 1)
    e = e * e * (3 - 2 * e)
    h = round((y1 - y0) * tw / (x1 - x0))
    return Image.fromarray((e * 255).astype(np.uint8)).resize((tw, h), Image.LANCZOS)
os.makedirs(out, exist_ok=True)
xs_split = split - x0
d = dark_cov.copy(); d[:, split:] = 0; crisp(d, 0.5).save(f"{out}/orchid.png")
d = dark_cov.copy(); d[:, :split] = 0; crisp(d, 0.42).save(f"{out}/spare.png")
crisp(red_cov, 0.5).save(f"{out}/bar.png")
# brand red = median of solid red pixels
solid = redness > 0.7
print("red", np.median(a[solid], 0) * 255, "split_frac", xs_split / (x1 - x0))
