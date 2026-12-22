"""v13 prep: split the source into its shots (its opening white flash, the flash + fade to black at ~32.5 s and its
own end card are left out); remove the duplicated (stuttering) frames with mpdecimate and re-time each shot to a
smooth 30 fps with motion-compensated interpolation; then write it twice as lossless PNGs — as is (raw/) and
2-pass vid.stab stabilised (stab/) — so the steadier one can be picked per shot by measurement.
usage: python3 prep.py SRC.mp4 WORK_DIR"""
import os
import subprocess
import sys
from multiprocessing import Pool

SRC, WORK = sys.argv[1], sys.argv[2]
# (name, first frame, end frame exclusive)
SEGS = [("hopper", 2, 95), ("blank", 95, 153), ("foil", 153, 186), ("former", 186, 242), ("turret", 242, 276),
        ("packout", 276, 320), ("cello", 320, 364), ("star", 364, 398), ("guide", 398, 427), ("wrapped", 427, 460),
        ("cartoner", 460, 494), ("cinside", 494, 528), ("carton", 528, 561), ("cartons", 561, 606),
        ("cartons2", 606, 639), ("belts", 639, 673), ("sealer", 673, 768), ("cout", 768, 819), ("check", 819, 854),
        ("case", 854, 945), ("stock", 945, 974), ("cases", 977, 987)]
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
