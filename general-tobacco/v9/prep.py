"""v9 prep: split the source into its shots (the sister-company end card is dropped), stabilise each hand-held shot
(2-pass vid.stab, smoothing keeps the intended camera moves, static optimal zoom so no borders) and write lossless
PNGs.  usage: python3 prep.py SRC.mp4 WORK_DIR"""
import os
import subprocess
import sys
from multiprocessing import Pool

SRC, WORK = sys.argv[1], sys.argv[2]
SEGS = [("hopper", 0, 276), ("packer", 277, 641), ("transfer", 642, 827), ("cartoner", 828, 1140), ("output", 1141, 1318)]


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
         f"vidstabtransform=input={trf}:smoothing=24:optzoom=1:interpol=bicubic:crop=black",
         "-pix_fmt", "rgb24", os.path.join(out, "%05d.png")])
    print(name, len(os.listdir(out)), flush=True)


if __name__ == "__main__":
    with Pool(5) as p:
        p.map(prep, SEGS)
