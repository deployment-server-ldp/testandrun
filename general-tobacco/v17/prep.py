"""v17 prep: cut the source (1440x2560 HEVC, 30 fps) into shots at 1080x1920 (Lanczos), lossless PNGs, plus a
vid.stab-stabilised copy of each (the steadier one is picked afterwards).  usage: python3 prep.py SRC WORK_DIR"""
import os
import subprocess
import sys
from multiprocessing import Pool

SRC, WORK = sys.argv[1], sys.argv[2]
# (name, first frame, end frame exclusive) — source order
SEGS = [("thread", 0, 54), ("gears", 66, 160), ("garniture", 162, 302), ("hopper", 312, 420),
        ("rollers", 420, 520), ("drums", 520, 632), ("wheel", 636, 690), ("tipping", 690, 880),
        ("output", 1080, 1262), ("belt", 1290, 1500), ("belt2", 1600, 1800), ("curve", 1800, 1900),
        ("chute", 1900, 2072), ("delivery", 2076, 2282)]


def run(c):
    subprocess.run(c, check=True)


def prep(seg):
    name, f0, f1 = seg
    d = os.path.join(WORK, "seg", name)
    raw, stab = os.path.join(WORK, "raw", name), os.path.join(WORK, "stab", name)
    for x in (d, raw, stab):
        os.makedirs(x, exist_ok=True)
    mkv = os.path.join(d, "raw.mkv")
    run(["ffmpeg", "-v", "error", "-y", "-i", SRC, "-vf",
         f"select='between(n,{f0},{f1 - 1})',setpts=PTS-STARTPTS,scale=1080:1920:flags=lanczos",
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
