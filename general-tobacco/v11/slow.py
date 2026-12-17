"""Motion-interpolated slow motion for v11 rev 2.  usage: python3 slow.py WORK_DIR
For every shot edit.py marks with speed < 1: take its first n source frames from shots/<name>/ and write
slow/<name>/ at that speed (minterpolate, motion-compensated, bidirectional), lossless PNGs."""
import os
import shutil
import subprocess
import sys
from multiprocessing import Pool

import edit as E

WORK = sys.argv[1]


def run(s):
    out = os.path.join(WORK, "slow", s["name"])
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    src = os.path.join(WORK, "shots", s["name"], "%05d.png")
    f = (f"trim=end_frame={s['n']},setpts=PTS/{s['speed']:.5f},"
         "minterpolate=fps=30:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1:scd=none")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "30", "-i", src, "-vf", f, "-pix_fmt", "rgb24",
                    os.path.join(out, "%05d.png")], check=True)
    return s["name"], s["speed"], s["need"], len(os.listdir(out))


if __name__ == "__main__":
    with Pool(4) as p:
        for r in p.imap_unordered(run, [s for s in E.SHOTS if s["speed"] < 1.0]):
            print(*r, flush=True)
