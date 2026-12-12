"""v8 prep: per source shot -> drop the duplicate frames baked into the source (they stutter), re-time to a smooth
30 fps with motion-compensated interpolation, then stabilise the hand-held shake (vid.stab, 2 pass, static optimal
zoom so no borders).  usage: python3 prep.py SRC.mp4 WORK_DIR [shot ...]
Writes WORK_DIR/shots/<name>/00001.png ... (lossless)."""
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np

from edit import SEGMENTS

SRC, WORK = sys.argv[1], sys.argv[2]
FPS = 30


def run(cmd):
    subprocess.run(cmd, check=True)


def small_diffs(f0, f1):
    raw = os.path.join(WORK, "small.raw")
    a = np.memmap(raw, np.uint8, "r").reshape(-1, 480, 270, 3)[f0:f1 + 1].astype(np.float32)
    return np.abs(np.diff(a, axis=0)).mean(axis=(1, 2, 3))


def prep(seg):
    name, f0, f1, smooth = seg
    d = os.path.join(WORK, "seg", name)
    raw = os.path.join(d, "raw")
    out = os.path.join(WORK, "shots", name)
    os.makedirs(raw, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    # 1. extract the shot losslessly
    run(["ffmpeg", "-v", "error", "-y", "-i", SRC, "-vf", f"select='between(n,{f0},{f1})'", "-vsync", "0",
         os.path.join(raw, "%05d.png")])
    # 2. drop duplicates, keep their true timing (concat list with durations)
    dif = small_diffs(f0, f1)
    keep = [0] + [i + 1 for i, v in enumerate(dif) if v >= 0.8]
    lst = os.path.join(d, "list.txt")
    with open(lst, "w") as fh:
        for j, k in enumerate(keep):
            nxt = keep[j + 1] if j + 1 < len(keep) else (f1 - f0 + 1)
            fh.write(f"file '{os.path.join(raw, f'{k + 1:05d}.png')}'\nduration {(nxt - k) / FPS:.6f}\n")
        fh.write(f"file '{os.path.join(raw, f'{keep[-1] + 1:05d}.png')}'\n")
    smooth_mkv = os.path.join(d, "smooth.mkv")
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-vf",
         f"minterpolate=fps={FPS}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,"
         f"trim=end_frame={f1 - f0 + 1}", "-c:v", "ffv1", "-pix_fmt", "yuv444p", smooth_mkv])
    # 3. stabilise (2-pass vid.stab)
    trf = os.path.join(d, "t.trf")
    run(["ffmpeg", "-v", "error", "-y", "-i", smooth_mkv, "-vf",
         f"vidstabdetect=shakiness=7:accuracy=15:stepsize=6:mincontrast=0.2:result={trf}", "-f", "null", "-"])
    run(["ffmpeg", "-v", "error", "-y", "-i", smooth_mkv, "-vf",
         f"vidstabtransform=input={trf}:smoothing={smooth}:optzoom=1:interpol=bicubic:crop=black",
         "-pix_fmt", "rgb24", os.path.join(out, "%05d.png")])
    print(name, "kept", len(keep), "of", f1 - f0 + 1, "->", len(os.listdir(out)), flush=True)


if __name__ == "__main__":
    raw = os.path.join(WORK, "small.raw")
    if not os.path.exists(raw):
        run(["ffmpeg", "-v", "error", "-y", "-i", SRC, "-vf", "scale=270:480", "-pix_fmt", "rgb24", "-f", "rawvideo", raw])
    segs = [s for s in SEGMENTS if len(sys.argv) < 4 or s[0] in sys.argv[3:]]
    with Pool(4) as p:
        p.map(prep, segs, chunksize=1)
