"""v12 prep: split the source into its shots (the source's own orange light-leak at ~32 s and its fade to black at
the end are left out), write each shot twice as lossless PNGs — original frames (raw/) and 2-pass vid.stab
stabilised (stab/) — so the steadier one can be picked per shot by measurement.
usage: python3 prep.py SRC.mp4 WORK_DIR"""
import os
import subprocess
import sys
from multiprocessing import Pool

SRC, WORK = sys.argv[1], sys.argv[2]
# (name, first frame, end frame exclusive)
SEGS = [("output", 0, 48), ("pour", 48, 109), ("tipper", 109, 151), ("hall", 151, 230), ("drum", 230, 254),
        ("hmi", 254, 320), ("maker", 320, 564), ("cabinet", 564, 603), ("belt", 603, 628), ("tipping", 628, 955),
        ("catcher", 988, 1066), ("cigs", 1066, 1122), ("trayfill", 1122, 1186), ("unloader", 1186, 1220),
        ("tray", 1220, 1284), ("loading", 1284, 1337), ("mantray", 1337, 1411), ("trayclose", 1411, 1450),
        ("push", 1450, 1495), ("rack", 1495, 1550)]


def run(c):
    subprocess.run(c, check=True)


def prep(seg):
    name, f0, f1 = seg
    d = os.path.join(WORK, "seg", name)
    raw, stab = os.path.join(WORK, "raw", name), os.path.join(WORK, "stab", name)
    for x in (d, raw, stab):
        os.makedirs(x, exist_ok=True)
    mkv = os.path.join(d, "raw.mkv")
    run(["ffmpeg", "-v", "error", "-y", "-i", SRC, "-vf", f"select='between(n,{f0},{f1 - 1})',setpts=N/30/TB",
         "-r", "30", "-an", "-c:v", "ffv1", "-pix_fmt", "yuv444p", mkv])
    run(["ffmpeg", "-v", "error", "-y", "-i", mkv, "-pix_fmt", "rgb24", os.path.join(raw, "%05d.png")])
    trf = os.path.join(d, "t.trf")
    run(["ffmpeg", "-v", "error", "-y", "-i", mkv, "-vf",
         f"vidstabdetect=shakiness=6:accuracy=15:stepsize=6:mincontrast=0.2:result={trf}", "-f", "null", "-"])
    run(["ffmpeg", "-v", "error", "-y", "-i", mkv, "-vf",
         f"vidstabtransform=input={trf}:smoothing=20:optzoom=1:interpol=bicubic:crop=black",
         "-pix_fmt", "rgb24", os.path.join(stab, "%05d.png")])
    return name, len(os.listdir(raw)), len(os.listdir(stab))


if __name__ == "__main__":
    with Pool(4) as p:
        for r in p.imap_unordered(prep, SEGS):
            print(*r, flush=True)
