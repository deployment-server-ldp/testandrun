"""Synthesize the score + SFX for the General Tobacco Karachi commercial.

Original music (no samples): 120 BPM dark industrial-cinematic pulse in D minor,
mechanical 16th ticks, sidechained sub bass, pluck arp after the GT stamp,
braams/impacts/whooshes/risers locked to the edit in timeline.py.
usage: python3 render_audio.py OUT.wav
"""
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

import timeline as TL

SR = 48000
SEGS, TOTAL = TL.build()
N = int(TOTAL * SR)
rng = np.random.default_rng(11)
BEAT = TL.BEAT

INTRO_HIT = 1.75
stamp = next(s for s in SEGS if s["kind"] == "stamp")
outro = next(s for s in SEGS if s.get("outro"))
T_MAIN = TL.INTRO
T_STAMP = stamp["t0"]
T_OUTRO = outro["t0"]
T_LOGO = T_OUTRO + 1.6


def buf():
    return np.zeros((N, 2), np.float32)


def place(dst, sig, t, gain=1.0, pan=0.0):
    if sig.ndim == 1:
        l, r = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
        sig = np.stack([sig * l * 1.414, sig * r * 1.414], 1)
    i = int(t * SR)
    if i >= N:
        return
    j = min(N, i + len(sig))
    if i < 0:
        sig = sig[-i:]
        i = 0
        j = min(N, len(sig))
    dst[i:j] += sig[: j - i] * gain


def lp(x, f, o=2):
    return sosfilt(butter(o, f, "low", fs=SR, output="sos"), x, axis=0)


def hp(x, f, o=2):
    return sosfilt(butter(o, f, "high", fs=SR, output="sos"), x, axis=0)


def bp(x, f1, f2, o=2):
    return sosfilt(butter(o, [f1, f2], "band", fs=SR, output="sos"), x, axis=0)


def tt(d):
    return np.arange(int(d * SR)) / SR


def saw(f, t, phase=0.0):
    ph = (np.cumsum(np.broadcast_to(f, t.shape)) / SR + phase) % 1.0
    return 2 * ph - 1


def reverb(x, decay=1.8, wet=0.35, pre=0.02):
    n = int(decay * SR)
    tt_ = np.arange(n) / SR
    ir = np.stack([rng.standard_normal(n), rng.standard_normal(n)], 1) * np.exp(-tt_ * 6.9 / decay)[:, None]
    ir = lp(ir, 6000)
    ir[: int(pre * SR)] = 0
    ir /= np.sqrt((ir ** 2).sum(0))
    if x.ndim == 1:
        x = np.stack([x, x], 1)
    y = np.stack([fftconvolve(x[:, c], ir[:, c])[: len(x) + n] for c in range(2)], 1)
    out = np.zeros_like(y)
    out[: len(x)] = x * (1 - wet)
    out += y * wet
    return out


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


# ------------------------------------------------------------------ instruments

def kick(heavy=1.0):
    t = tt(0.5)
    f = 42 + 110 * np.exp(-t * 28)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * (6 / heavy))
    click = hp(rng.standard_normal(len(t)), 2500) * np.exp(-t * 220) * 0.25
    return np.tanh((s + click) * 1.6) * 0.9


def clap():
    t = tt(0.35)
    n = rng.standard_normal(len(t))
    env = np.exp(-t * 18)
    for d in (0.0, 0.011, 0.022):
        env = env + (t >= d) * np.exp(-np.clip(t - d, 0, None) * 120) * 0.6
    return bp(n * env, 900, 5200) * 0.6


def hat(open_=False):
    t = tt(0.25 if open_ else 0.06)
    n = hp(rng.standard_normal(len(t)), 7500, 4)
    return n * np.exp(-t * (14 if open_ else 70)) * 0.35


def tick():
    """Metallic machine tick: inharmonic partials, very short."""
    t = tt(0.07)
    s = sum(np.sin(2 * np.pi * f * t) * a for f, a in ((2310, 1), (3870, 0.6), (5420, 0.4), (1530, 0.5)))
    return s * np.exp(-t * 90) * 0.18


def impact(size=1.0):
    t = tt(3.5)
    f = 30 + 90 * np.exp(-t * 9)
    boom = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 1.6 / size)
    body = lp(rng.standard_normal(len(t)), 1800) * np.exp(-t * 7) * 0.8
    crack = hp(rng.standard_normal(len(t)), 3000) * np.exp(-t * 40) * 0.35
    metal = sum(np.sin(2 * np.pi * f0 * t) for f0 in (187, 311, 523, 829)) * np.exp(-t * 3.5) * 0.06
    s = np.tanh((boom * 1.4 + body + crack + metal) * 1.3)
    return reverb(s, decay=3.2, wet=0.4) * 0.95


def braam(root=38, d=4.0):
    t = tt(d)
    s = np.zeros(len(t))
    for m, a in ((root, 1.0), (root + 7, 0.6), (root + 12, 0.5), (root + 15, 0.25)):
        for det in (-0.12, 0.0, 0.13):
            s += saw(mtof(m + det), t, rng.random()) * a
    env = np.minimum(1, t / 0.04) * np.exp(-t * 0.7)
    # filter swell
    s = lp(s, 400) * 0.6 + lp(s, 2200) * 0.4 * np.exp(-t * 2.5)
    return reverb(np.tanh(s * env * 0.6), 3.5, 0.35) * 0.55


def whoosh(d=0.5, peak=0.5, up=True):
    t = tt(d)
    n = rng.standard_normal(len(t))
    env = np.exp(-((t - peak * d) / (d * 0.22)) ** 2)
    out = np.zeros(len(t))
    # sweep by blocks of band-passed noise
    blocks = 16
    for b in range(blocks):
        a, z = b * len(t) // blocks, (b + 1) * len(t) // blocks
        fc = 300 + 3500 * (b / blocks if up else 1 - b / blocks)
        seg = bp(n, fc * 0.6, min(fc * 1.6, 20000))[a:z]
        out[a:z] = seg
    s = out * env
    return np.stack([s * np.linspace(1.2, 0.5, len(t)), s * np.linspace(0.5, 1.2, len(t))], 1) * 0.6


def riser(d=2.0):
    t = tt(d)
    n = rng.standard_normal(len(t))
    out = np.zeros(len(t))
    blocks = 24
    for b in range(blocks):
        a, z = b * len(t) // blocks, (b + 1) * len(t) // blocks
        fc = 400 * 2 ** (4 * b / blocks)
        out[a:z] = bp(n, fc * 0.7, min(fc * 1.5, 20000))[a:z]
    tone = saw(mtof(50) * 2 ** (np.linspace(0, 1, len(t)) * 1.0), t)
    s = (out * 0.8 + lp(tone, 3000) * 0.18) * (t / d) ** 2.2
    return reverb(s, 1.5, 0.3) * 0.5


def sub_hit():
    t = tt(1.6)
    f = 55 * np.exp(-t * 1.2) + 28
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 2.0) * 0.8


def shimmer():
    t = tt(0.6)
    n = hp(rng.standard_normal(len(t)), 6000)
    return reverb(n * (t / 0.6) ** 3 * np.exp(-np.clip(t - 0.55, 0, None) * 80), 1.2, 0.5) * 0.25


def glitch_sfx():
    t = tt(0.18)
    sq = np.sign(np.sin(2 * np.pi * (220 + 1800 * rng.random()) * t))
    gate = (np.floor(t * 70) % 2)
    return lp(sq * gate, 5000) * 0.12


# ------------------------------------------------------------------ score

# progression per 2-beat... one chord per bar (4 beats = 2 s): Dm  Bb  Gm  A
CHORDS = [(50, 53, 57), (46, 50, 53), (43, 46, 50), (45, 49, 52)]
ROOTS = [38, 34, 31, 33]


def chord_at(t):
    return int(t // (4 * BEAT)) % 4


def pad_track():
    out = buf()
    t = tt(TOTAL)
    s = np.zeros((len(t), 2))
    for ci in range(int(TOTAL // 2) + 1):
        t0 = ci * 2.0
        seg = tt(2.6)
        ch = CHORDS[ci % 4]
        voice = np.zeros((len(seg), 2))
        for m in ch:
            for k, det in enumerate((-0.09, 0.0, 0.08)):
                v = saw(mtof(m + det), seg, rng.random())
                voice[:, k % 2] += v
                voice[:, (k + 1) % 2] += v * 0.5
        env = np.minimum(1, seg / 0.5) * np.minimum(1, (2.6 - seg) / 0.6)
        place(out, voice * env[:, None] * 0.05, t0)
    out = lp(out, 1100, 2)
    return out


def bass_track():
    out = buf()
    t0 = T_MAIN
    n8 = 0
    t = t0
    while t < T_OUTRO - 0.01:
        if T_STAMP - BEAT <= t < T_STAMP + BEAT * 0:  # drop-out before stamp
            t += BEAT / 2
            continue
        if T_STAMP <= t < T_STAMP + TL.STAMP:
            t += BEAT / 2
            continue
        r = ROOTS[chord_at(t)]
        d = BEAT / 2
        seg = tt(d)
        f = mtof(r)
        s = np.sin(2 * np.pi * f * seg) + 0.35 * np.tanh(3 * saw(f, seg))
        env = np.minimum(1, seg / 0.004) * np.exp(-seg * 5)
        # sidechain shape: quieter on the downbeat (kick), pumping on the off
        g = 0.55 if n8 % 2 == 0 else 1.0
        place(out, lp(s * env, 420) * 0.32 * g, t)
        n8 += 1
        t += d
    return out


def arp_track():
    out = buf()
    step = BEAT / 4
    t = T_STAMP + TL.STAMP
    i = 0
    pattern = [0, 1, 2, 1, 0, 2, 1, 2]
    while t < T_OUTRO - 0.01:
        ch = CHORDS[chord_at(t)]
        m = ch[pattern[i % 8]] + 12 + (12 if i % 16 >= 12 else 0)
        seg = tt(0.25)
        f = mtof(m)
        s = saw(f, seg) * 0.6 + saw(f * 1.004, seg) * 0.4
        s = lp(s * np.exp(-seg * 16), 2600)
        place(out, s * 0.08, t, pan=0.45 if i % 2 else -0.45)
        i += 1
        t += step
    # ping-pong delay
    d = int(BEAT * 0.75 * SR)
    y = out.copy()
    y[d:, 0] += out[:-d, 1] * 0.35
    y[2 * d:, 1] += out[:-2 * d, 0] * 0.25
    return y


def drums_track():
    out = buf()
    b = 0
    t = T_MAIN
    while t < T_OUTRO - 0.01:
        in_drop = T_STAMP - BEAT <= t < T_STAMP + TL.STAMP
        if not in_drop:
            heavy = 1.3 if (t - T_STAMP) > 0 else 1.0
            place(out, kick(heavy), t, 0.95)
            if b % 2 == 1 and t > T_MAIN + 4 * BEAT:
                place(out, clap(), t, 0.55)
            for s16 in range(4):
                ts = t + s16 * BEAT / 4
                vel = (0.5, 0.25, 0.8, 0.3)[s16]
                place(out, hat(open_=(s16 == 2 and b % 4 == 3)), ts, vel * 0.6, pan=0.25)
                place(out, tick(), ts + 0.004, vel * (0.9 if s16 % 2 else 0.5), pan=-0.35)
        b += 1
        t += BEAT
    # snare roll into the stamp
    for k in range(8):
        tr = T_STAMP - BEAT + k * BEAT / 8
        place(out, clap(), tr, 0.15 + 0.06 * k)
    return reverb(out, 0.9, 0.12)[:N]


def sfx_track():
    out = buf()
    # intro: riser into title hit, line draw shimmer, exit whoosh
    place(out, riser(1.6), INTRO_HIT - 1.6, 0.8)
    place(out, shimmer(), 0.35, 0.8)
    place(out, impact(1.2), INTRO_HIT, 1.0)
    place(out, sub_hit(), INTRO_HIT, 0.8)
    place(out, braam(38, 3.5), INTRO_HIT, 0.5)
    place(out, whoosh(0.7, 0.75, up=True), TL.INTRO - 0.55, 0.9)
    # per-cut transition sound design
    for s in SEGS:
        if s["kind"] != "shot":
            continue
        tc, tin = s["t0"], s.get("tin")
        if tin and tin.startswith("whip"):
            place(out, whoosh(0.45, 0.6), tc - 0.27, 0.75)
        elif tin == "zoom":
            place(out, whoosh(0.6, 0.7, up=True), tc - 0.42, 0.6)
            place(out, sub_hit(), tc, 0.35)
        elif tin == "flash":
            place(out, shimmer(), tc - 0.55, 0.9)
            place(out, impact(0.6), tc, 0.4)
        elif tin == "leak":
            place(out, whoosh(0.8, 0.5, up=False), tc - 0.4, 0.45)
        elif tin == "glitch":
            place(out, glitch_sfx(), tc - 0.06, 1.0)
        elif tin == "cut":
            place(out, impact(0.35), tc, 0.22)
    # GT stamp: riser, silence beat, slam
    place(out, riser(2.0), T_STAMP - 2.0, 0.9)
    place(out, impact(1.5), T_STAMP + 0.12, 1.1)
    place(out, sub_hit(), T_STAMP + 0.12, 1.0)
    place(out, braam(38, 2.0), T_STAMP + 0.12, 0.45)
    # outro: logo lock
    place(out, riser(1.4), T_LOGO - 1.4, 0.7)
    place(out, impact(1.6), T_LOGO, 1.15)
    place(out, sub_hit(), T_LOGO, 1.0)
    place(out, braam(38, 4.5), T_LOGO, 0.75)
    place(out, shimmer(), T_LOGO + 0.6, 0.6)
    return out


def main():
    music = pad_track() + bass_track() + drums_track() + arp_track()
    # duck music slightly around big hits
    t = np.arange(N) / SR
    duck = np.ones(N)
    for th in (INTRO_HIT, T_STAMP + 0.12, T_LOGO):
        duck -= 0.45 * np.exp(-np.clip(t - th, 0, None) * 3) * (t >= th)
    # intro & outro: pad-led, drums fade in/out
    mix = music * duck[:, None] + sfx_track()
    mix = hp(mix, 28)
    fade = np.clip((TOTAL - t) / 0.6, 0, 1)
    mix *= fade[:, None]
    mix = np.tanh(mix * 1.1) * 0.9
    mix /= np.abs(mix).max() / 0.89
    wavfile.write(sys.argv[1], SR, mix.astype(np.float32))
    print("wrote", sys.argv[1], f"{TOTAL:.2f}s")


if __name__ == "__main__":
    main()
