"""v20 prep (YouTube, landscape): split the source (1920x1088 H.264, ~49.3 fps, an already-cut 73.7 s montage of 43
shots) into its shots, 2 source frames in from every cut; crop to 1920x1080; convert to 30 fps by motion-compensated
interpolation (no judder from dropped frames); lossless PNGs; each shot is cut by seeking to its first frame's own timestamp. Left out: a blurred close-up pass of a brown carton
(source frames 3239-3289) inside the case-packing shot.  usage: python3 prep.py SRC WORK_DIR [only,these,shots]"""
import os
import shutil
import subprocess
import sys
from multiprocessing import Pool

SRC, WORK = sys.argv[1], sys.argv[2]
# (name, first source frame, end source frame exclusive)
SEGS = [("s01", 2, 128), ("s02", 133, 169), ("s03", 173, 255), ("s04", 259, 330), ("s05", 334, 427),
        ("s06", 431, 515), ("s07", 519, 602), ("s08", 606, 686), ("s09", 690, 773), ("s10", 777, 862),
        ("s11", 866, 945), ("s12", 949, 1033), ("s13", 1037, 1119), ("s14", 1123, 1206), ("s15", 1210, 1297),
        ("s16", 1301, 1381), ("s17", 1385, 1464), ("s18", 1468, 1583), ("s19", 1587, 1681), ("s20", 1685, 1724),
        ("s21", 1728, 1809), ("s22", 1813, 1899), ("s23", 1903, 1983), ("s24", 1987, 2070), ("s25", 2074, 2159),
        ("s26", 2163, 2243), ("s27", 2247, 2330), ("s28", 2334, 2428), ("s29", 2432, 2501), ("s30", 2505, 2590),
        ("s31", 2594, 2741), ("s32", 2745, 2807), ("s33", 2811, 2845), ("s34", 2849, 2941), ("s35", 2945, 3025),
        ("s36", 3029, 3114), ("s37", 3118, 3200), ("s38", 3204, 3237), ("s39", 3290, 3370), ("s40", 3374, 3414),
        ("s41", 3418, 3461), ("s42", 3465, 3546), ("s43", 3550, 3629)]
MI = "minterpolate=fps=30:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1:scd=none"


PTS = None


def prep(seg):
    """seek straight to the first frame's own timestamp (frame-accurate), take exactly f1 - f0 frames"""
    name, f0, f1 = seg
    out = os.path.join(WORK, "raw", name)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    t0 = PTS[f0] - 0.002
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.6f}", "-i", SRC, "-vf",
                    f"trim=end_frame={f1 - f0},setpts=(N)/(49.313*TB),crop=1920:1080:0:4,{MI}",
                    "-an", "-pix_fmt", "rgb24", os.path.join(out, "%05d.png")], check=True)
    return name, f1 - f0, len(os.listdir(out))


def _pts():
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "packet=pts_time", "-of",
                        "csv=p=0", SRC], capture_output=True, text=True, check=True).stdout.split()
    return sorted(float(x) for x in r if x)


PTS = _pts()

if __name__ == "__main__":
    only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
    with Pool(4) as p:
        for r in p.imap(prep, [s for s in SEGS if only is None or s[0] in only]):
            print(*r, flush=True)
