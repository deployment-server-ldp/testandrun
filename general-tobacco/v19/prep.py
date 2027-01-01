"""v19 prep: split the source (720x1280 VP9, 30 fps) into its nine shots — the fade to black at the end (from frame
380) is left out; drop exact repeats and fill them by motion interpolation (de-stutter); write raw and
vid.stab-stabilised PNGs (the steadier one is picked afterwards).  usage: python3 prep.py SRC WORK_DIR"""
import os
import subprocess
import sys
from multiprocessing import Pool

SRC, WORK = sys.argv[1], sys.argv[2]
# (name, first frame, end frame exclusive)
SEGS = [("drum", 1, 52), ("belt", 54, 93), ("gears", 110, 152), ("bands", 154, 189), ("tobacco", 191, 236),
        ("gauges", 238, 277), ("reddrums", 279, 306), ("maker", 308, 349), ("tray", 351, 379)]
MI = "minterpolate=fps=30:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1:scd=none"


def run(c):
    subprocess.run(c, check=True)


def prep(seg):
    name, f0, f1 = seg
    d = os.path.join(WORK, "seg", name)
    raw, stab = os.path.join(WORK, "raw", name), os.path.join(WORK, "stab", name)
    for x in (d, raw, stab):
        os.makedirs(x, exist_ok=True)
    mkv = os.path.join(d, "raw.mkv")
    # keep source timing, drop exact repeats, then fill the gaps by motion interpolation (de-stutter)
    run(["ffmpeg", "-v", "error", "-y", "-i", SRC, "-vf",
         f"select='between(n,{f0},{f1 - 1})',setpts=PTS-STARTPTS,mpdecimate=hi=64*3:lo=64*1:frac=0.2,{MI}",
         "-an", "-c:v", "ffv1", "-pix_fmt", "yuv444p", mkv])
    run(["ffmpeg", "-v", "error", "-y", "-i", mkv, "-pix_fmt", "rgb24", os.path.join(raw, "%05d.png")])
    trf = os.path.join(d, "t.trf")
    run(["ffmpeg", "-v", "error", "-y", "-i", mkv, "-vf",
         f"vidstabdetect=shakiness=6:accuracy=15:stepsize=6:mincontrast=0.2:result={trf}", "-f", "null", "-"])
    run(["ffmpeg", "-v", "error", "-y", "-i", mkv, "-vf",
         f"vidstabtransform=input={trf}:smoothing=20:optzoom=1:interpol=bicubic:crop=black",
         "-pix_fmt", "rgb24", os.path.join(stab, "%05d.png")])
    return name, f1 - f0, len(os.listdir(raw))


if __name__ == "__main__":
    with Pool(4) as p:
        for r in p.imap_unordered(prep, SEGS):
            print(*r, flush=True)
