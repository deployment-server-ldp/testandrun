"""v14 prep: split the source into its shots (its dip to black at ~4 s, its fade at ~48 s and its own end card are
left out); drop any exact repeats and re-time to a smooth 30 fps with motion-compensated interpolation; then write it twice as lossless PNGs — as is (raw/) and
2-pass vid.stab stabilised (stab/) — so the steadier one can be picked per shot by measurement.
usage: python3 prep.py SRC.mp4 WORK_DIR"""
import os
import subprocess
import sys
from multiprocessing import Pool

SRC, WORK = sys.argv[1], sys.argv[2]
# (name, first frame, end frame exclusive)
SEGS = [("tilt", 0, 15), ("roll", 15, 113), ("wide", 127, 180), ("hopper", 180, 223), ("pour", 223, 266),
        ("tobacco", 266, 310), ("bobbin", 310, 352), ("cover", 352, 392), ("rollers", 392, 435), ("rollers2", 435, 478),
        ("nozzles", 478, 520), ("motor", 520, 561), ("drums", 561, 604), ("operator", 604, 648), ("filters", 648, 688),
        ("tipbobbin", 688, 728), ("tipping", 728, 772), ("tipping2", 772, 806), ("tipping3", 806, 856),
        ("catcher", 856, 900), ("chute", 900, 941), ("output", 941, 984), ("output2", 984, 1026),
        ("trayfill", 1026, 1068), ("trayfill2", 1068, 1111), ("trayfill3", 1111, 1152), ("empty", 1152, 1194),
        ("traymove", 1194, 1236), ("full", 1236, 1279), ("hands", 1279, 1321), ("full2", 1321, 1363),
        ("full3", 1363, 1406), ("last", 1406, 1444)]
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
