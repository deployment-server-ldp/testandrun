"""v9 prep: split the source into its shots , stabilise each hand-held shot
(2-pass vid.stab, smoothing keeps the intended camera moves, static optimal zoom so no borders) and write lossless
PNGs.  usage: python3 prep.py SRC.mp4 WORK_DIR"""
import os
import subprocess
import sys
from multiprocessing import Pool

SRC, WORK = sys.argv[1], sys.argv[2]
SEGS = [("tobacco", 0, 32), ("cigs", 33, 63), ("drum", 64, 112), ("badge", 113, 160), ("hall", 161, 237),
        ("panel", 238, 273), ("hopper", 274, 326), ("bobbin", 327, 385), ("filler", 386, 488), ("tray", 489, 570),
        ("wide", 571, 660), ("rack", 661, 766)]


def run(c):
    subprocess.run(c, check=True)


def prep(seg):
    name, f0, f1 = seg
    d = os.path.join(WORK, "seg", name)
    out = os.path.join(WORK, "shots", name)
    os.makedirs(d, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    mkv = os.path.join(d, "raw.mkv")
    run(["ffmpeg", "-v", "error", "-y", "-i", SRC, "-vf", f"select='between(n,{f0},{f1})',setpts=N/30/TB", "-r", "30",
         "-an", "-c:v", "ffv1", "-pix_fmt", "yuv444p", mkv])
    trf = os.path.join(d, "t.trf")
    run(["ffmpeg", "-v", "error", "-y", "-i", mkv, "-vf",
         f"vidstabdetect=shakiness=6:accuracy=15:stepsize=6:mincontrast=0.2:result={trf}", "-f", "null", "-"])
    run(["ffmpeg", "-v", "error", "-y", "-i", mkv, "-vf",
         f"vidstabtransform=input={trf}:smoothing=20:optzoom=1:interpol=bicubic:crop=black",
         "-pix_fmt", "rgb24", os.path.join(out, "%05d.png")])
    print(name, len(os.listdir(out)), flush=True)


if __name__ == "__main__":
    with Pool(4) as p:
        p.map(prep, SEGS)
