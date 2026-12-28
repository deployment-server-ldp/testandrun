"""v16 prep: split the source into its shots — people removed (client's brief): the operator lifting a tray (234-264),
the man carrying the tray and his hands (626-708, including the source's dissolve to him), the orange light-leak
flash (708-718) and the fade to black (788-) are left out; the blurred dissolve 458-505 too; drop exact
repeats and re-time to a smooth 30 fps with motion-compensated interpolation; then write it twice as lossless PNGs — as is (raw/) and
2-pass vid.stab stabilised (stab/) — so the steadier one can be picked per shot by measurement.
usage: python3 prep.py SRC.mp4 WORK_DIR"""
import os
import subprocess
import sys
from multiprocessing import Pool

SRC, WORK = sys.argv[1], sys.argv[2]
# (name, first frame, end frame exclusive)
SEGS = [("catcher", 2, 26), ("tipped", 26, 56), ("front", 56, 86), ("yellow", 86, 115), ("close", 115, 146),
        ("buttons", 146, 175), ("screen", 175, 203), ("screen2", 203, 234), ("maker", 264, 321), ("filters", 321, 351),
        ("drum", 351, 400), ("rodside", 400, 458), ("cigs2", 505, 536), ("panel2", 536, 565), ("trayfill", 565, 595),
        ("tray", 595, 626), ("hall", 718, 788)]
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
