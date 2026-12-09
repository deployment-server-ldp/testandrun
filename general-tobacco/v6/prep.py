"""Build one optical-flow slow-motion PNG sequence per shot.  usage: python3 prep.py SRC_FRAMES_DIR SRC.mp4 OUT_DIR"""
import os
import subprocess
import sys

import edit as E

src_dir, src, out = sys.argv[1:4]
for s in E.SHOTS:
    d = os.path.join(out, s["name"])
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        os.remove(os.path.join(d, f))
    n_src = s["f1"] - s["f0"] + 1
    if n_src == 1:
        import shutil
        shutil.copy(os.path.join(src_dir, f"{s['f0'] + 1:05d}.png"), os.path.join(d, "00001.png"))
        print(s["name"], "still", flush=True)
        continue
    stretch = s["nf"] / n_src          # >1 = slow motion
    t0, t1 = s["f0"] / 30, (s["f1"] + 1) / 30
    vf = (f"trim=start={t0:.4f}:end={t1:.4f},setpts=(PTS-STARTPTS)*{stretch:.4f},"
          "minterpolate=fps=30:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-vf", vf, "-frames:v", str(s["nf"]), "-pix_fmt", "rgb24",
                    os.path.join(d, "%05d.png")], check=True)
    got = len(os.listdir(d))
    print(s["name"], n_src, "->", s["nf"], f"x{1 / stretch:.2f}", "got", got, flush=True)
