"""Score + sound design for v2 "SILVER LINE": 90 BPM F minor, felt piano, strings,
clockwork ticks, taiko pulses, bell and impacts. No whooshes.  usage: python3 render_audio.py OUT.wav"""
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

import edit as E

SR = 48000
N = int(E.TOTAL * SR)
B = E.BEAT
rng = np.random.default_rng(21)


def buf():
    return np.zeros((N, 2))


def tt(d):
    return np.arange(int(d * SR)) / SR


def lp(x, f, o=2):
    return sosfilt(butter(o, f, "low", fs=SR, output="sos"), x, axis=0)


def hp(x, f, o=2):
    return sosfilt(butter(o, f, "high", fs=SR, output="sos"), x, axis=0)


def bp(x, a, b, o=2):
    return sosfilt(butter(o, [a, b], "band", fs=SR, output="sos"), x, axis=0)


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def place(dst, sig, t, g=1.0, pan=0.0):
    if sig.ndim == 1:
        sig = np.stack([sig * np.cos((pan + 1) * np.pi / 4), sig * np.sin((pan + 1) * np.pi / 4)], 1) * 1.414
    i = int(round(t * SR))
    if i >= N or i + len(sig) <= 0:
        return
    if i < 0:
        sig, i = sig[-i:], 0
    j = min(N, i + len(sig))
    dst[i:j] += sig[: j - i] * g


def reverb(x, decay=2.5, wet=0.35, keep=False):
    n = int(decay * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal((n, 2)) * np.exp(-t * 6.9 / decay)[:, None]
    ir = lp(ir, 5000)
    ir[: int(0.025 * SR)] *= np.linspace(0, 1, int(0.025 * SR))[:, None]
    ir /= np.sqrt((ir ** 2).sum(0))
    if x.ndim == 1:
        x = np.stack([x, x], 1)
    y = np.stack([fftconvolve(x[:, c], ir[:, c]) for c in range(2)], 1)
    out = y * wet
    out[: len(x)] += x * (1 - wet)
    return out[: len(x)] if keep else out


def saw(f, t, ph=0.0):
    p = (np.cumsum(np.broadcast_to(f, t.shape)) / SR + ph) % 1
    return 2 * p - 1


# ------------------------------------------------------------- instruments

def piano(m, d=3.0, vel=0.8):
    t = tt(d)
    f0 = mtof(m)
    s = np.zeros(len(t))
    for n in range(1, 9):
        fn = n * f0 * np.sqrt(1 + 0.0004 * n * n)
        if fn > 12000:
            break
        s += np.sin(2 * np.pi * fn * t + rng.random()) / n ** 1.4 * np.exp(-t * (0.5 + 0.45 * n) * (1 + (m - 60) / 40))
    hammer = lp(rng.standard_normal(len(t)), 1800) * np.exp(-t * 90) * 0.15
    s = (s + hammer) * np.minimum(1, t / 0.004)
    s = lp(s, 1500 + 2500 * vel)  # felt
    return s * vel * 0.32


def strings(ms, d, att=0.8, rel=0.8, cutoff=1400):
    t = tt(d)
    vib = 1 + 0.003 * np.sin(2 * np.pi * 5.2 * t)
    L = np.zeros(len(t))
    R = np.zeros(len(t))
    for m in ms:
        for k, det in enumerate((-0.1, -0.04, 0.03, 0.09)):
            v = saw(mtof(m + det) * vib, t, rng.random())
            (L if k % 2 else R)[:] += v
    env = np.minimum(1, t / att) * np.minimum(1, np.clip(d - t, 0, None) / rel)
    st = np.stack([L, R], 1) * env[:, None]
    return lp(st, cutoff) * 0.03


def ostinato(m, d=0.3):
    t = tt(d)
    f = mtof(m)
    s = saw(f, t) * 0.7 + np.sign(np.sin(2 * np.pi * f * t)) * 0.3
    return lp(s * np.exp(-t * 11) * np.minimum(1, t / 0.003), 1100) * 0.17


def taiko(size=1.0):
    t = tt(1.2)
    f = 52 + 70 * np.exp(-t * 18)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 5 / size)
    skin = lp(rng.standard_normal(len(t)), 900) * np.exp(-t * 28) * 0.6
    return reverb(np.tanh((body + skin) * 1.5), 1.6, 0.25) * 0.8


def tick(high=True):
    t = tt(0.06)
    f = (1950, 3120) if high else (1480, 2390)
    s = (np.sin(2 * np.pi * f[0] * t) + 0.5 * np.sin(2 * np.pi * f[1] * t)) * np.exp(-t * 110)
    return s * 0.12


def bell(m=84, d=3.0):
    t = tt(d)
    f0 = mtof(m)
    s = sum(a * np.sin(2 * np.pi * f0 * r * t) * np.exp(-t * dk)
            for r, a, dk in ((1, 1, 1.2), (2.76, 0.5, 2.2), (5.4, 0.25, 3.5), (8.93, 0.12, 5.0)))
    return reverb(s * np.minimum(1, t / 0.002), 2.5, 0.45) * 0.12


def impact(size=1.0):
    t = tt(3.0)
    f = 32 + 85 * np.exp(-t * 8)
    boom = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 1.5 / size)
    body = lp(rng.standard_normal(len(t)), 1400) * np.exp(-t * 9) * 0.6
    s = np.tanh((boom * 1.3 + body) * 1.2)
    return reverb(s, 3.0, 0.38) * 0.9


def sub(d=2.0):
    t = tt(d)
    f = 44 * np.exp(-t * 0.8) + 30
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 1.8) * 0.7


def click():
    t = tt(0.03)
    return hp(rng.standard_normal(len(t)), 4000) * np.exp(-t * 300) * 0.25


def key_click():
    t = tt(0.08)
    s = hp(rng.standard_normal(len(t)), 2500) * np.exp(-t * 160) * 0.35
    s += np.sin(2 * np.pi * 180 * t) * np.exp(-t * 60) * 0.3
    return s


def swell(ms, d):
    """Reverse piano/string swell into a hit (tonal, not a whoosh)."""
    s = strings(ms, d, att=d * 0.9, rel=0.02, cutoff=900)
    ramp = (np.arange(len(s)) / len(s)) ** 2.5
    return s * ramp[:, None] * 2.2


# ------------------------------------------------------------- score

CH = [(53, 56, 60), (49, 53, 56), (48, 51, 56), (46, 51, 55), (53, 56, 60), (49, 53, 56), (48, 52, 55), (53, 56, 60)]
ROOT = [41, 37, 44, 39, 41, 37, 36, 41]
MEL = [(0, 65), (1.5, 68), (2, 72), (3, 70),
       (4, 68), (5.5, 65), (6, 61), (7, 63),
       (8, 72), (9.5, 70), (10, 68), (11, 63),
       (12, 67), (13.5, 70), (14, 75), (15, 70),
       (16, 77), (17.5, 75), (18, 72), (19, 68),
       (20, 73), (21.5, 72), (22, 68), (23, 65),
       (24, 67), (25.5, 70), (26, 72), (27, 76)]
T_DROP_OUT = E.SHOTS[7]["t0"]  # outro: drums out


def score():
    mus = buf()
    pno = buf()
    for b, m in MEL:
        t = b * B
        vel = 0.55 if t < E.BRAND_HIT else 0.75
        place(pno, piano(m, 3.0, vel), t, 1.0, pan=(m - 68) / 20)
    for bar in range(7):
        place(pno, piano(ROOT[bar] - 12 + 12, 3.5, 0.5), bar * E.BAR, 0.9, -0.2)
    # final resolution chord on the logo hit
    for i, m in enumerate((29, 41, 53, 60, 65, 68, 72)):
        place(pno, piano(m, 6.0, 0.85), E.OUTRO_HIT + i * 0.012, 0.9, pan=(m - 55) / 40)
    mus += reverb(pno, 2.8, 0.38, keep=True)
    # strings: drone first bar, chords after
    st = buf()
    place(st, strings((41, 48), E.BAR + 0.6, att=1.5), 0.0, 1.0)
    for bar in range(1, 8):
        d = E.BAR + 0.5 if bar < 7 else 4.0
        place(st, strings(CH[bar] if bar > 1 else CH[bar][:2], d, att=0.5 if bar > 1 else 1.2), bar * E.BAR, 1.0 if bar > 1 else 0.8)
    place(st, strings((29, 41), E.BAR + 0.5, att=0.3, cutoff=500), 6 * E.BAR, 1.4)
    mus += reverb(st, 2.2, 0.3, keep=True)
    # ostinato strings (8ths) from the brand hit until the outro, octave lift after the freeze
    ost = buf()
    t = E.BRAND_HIT
    i = 0
    while t < T_DROP_OUT - 0.01:
        bar = int(t // E.BAR)
        pat = (0, 0, 2, 0, 1, 0, 2, 1)
        m = CH[bar][pat[i % 8]] - 12 + (12 if t > E.FREEZE_HIT + 0.4 else 0)
        if not (E.FREEZE_HIT - 0.01 <= t < E.FREEZE_HIT + 0.4):
            place(ost, ostinato(m), t, 1.0, pan=-0.3 if i % 2 else 0.3)
        i += 1
        t += B / 2
    mus += reverb(ost, 1.2, 0.2, keep=True)
    return mus


def percussion():
    p = buf()
    # clockwork ticks from bar 2, tick-tock 8ths
    t = E.BAR
    i = 0
    while t < T_DROP_OUT + E.BAR - 0.01:
        if not (E.FREEZE_HIT <= t < E.FREEZE_HIT + 0.4):
            g = 0.7 if t < T_DROP_OUT else 0.7 * (1 - (t - T_DROP_OUT) / E.BAR)
            place(p, tick(i % 2 == 0), t, g, pan=0.4 if i % 2 else -0.4)
        i += 1
        t += B / 2
    # heartbeat pulse bar 2, taiko groove after the brand hit
    for k in range(4):
        place(p, taiko(0.6), E.BAR + k * B, 0.35 if k % 2 == 0 else 0.22)
    t = E.BRAND_HIT
    while t < T_DROP_OUT - 0.01:
        rel = (t - E.BRAND_HIT) % E.BAR
        for off, g in ((0, 1.0), (2.5 * B, 0.6), (3 * B, 0.7)):
            tt_ = t + off
            if tt_ < T_DROP_OUT and not (E.FREEZE_HIT - 0.01 < tt_ < E.FREEZE_HIT + 0.4):
                place(p, taiko(1.0), tt_, g)
        t += E.BAR
    # roll into the outro hit
    for k in range(6):
        place(p, taiko(0.5), E.OUTRO_HIT - B * 1.5 + k * B / 4, 0.18 + 0.07 * k)
    return p


def sfx():
    s = buf()
    # intro grid lines: tiny clicks, collapse ping, cells opening
    for k in range(14):
        place(s, click(), 0.05 + k * 0.07, 0.5, pan=rng.uniform(-0.7, 0.7))
    place(s, bell(84), 1.0, 0.8)
    for k in range(18):
        place(s, click(), 1.0 + k * 0.06 + rng.random() * 0.03, 0.3, pan=rng.uniform(-0.8, 0.8))
    # brand hit
    place(s, swell(CH[1], 1.2), E.BRAND_HIT - 1.2, 0.8)
    place(s, impact(1.2), E.BRAND_HIT, 1.0)
    place(s, sub(), E.BRAND_HIT, 0.8)
    place(s, bell(89), E.BRAND_HIT, 0.7)
    # cut accents (gentle)
    for sh in E.SHOTS[1:]:
        if sh["tin"] in ("slats_v", "slats_h"):
            for j in range(6):
                place(s, click(), sh["t0"] + j * 0.037, 0.35, pan=-0.6 + j * 0.24)
        elif sh["tin"] in ("iris", "iris_gold"):
            place(s, bell(96, 2.0), sh["t0"], 0.45)
            place(s, sub(1.2), sh["t0"], 0.35)
    # freeze frame: shutter + impact + bell
    place(s, impact(0.9), E.FREEZE_HIT, 0.9)
    place(s, key_click(), E.FREEZE_HIT, 0.9)
    place(s, bell(91), E.FREEZE_HIT, 0.6)
    # outro lock
    place(s, swell((48, 52, 55), 1.8), E.OUTRO_HIT - 1.8, 0.9)
    place(s, impact(1.6), E.OUTRO_HIT, 1.15)
    place(s, sub(3.0), E.OUTRO_HIT, 1.0)
    place(s, bell(84, 4.0), E.OUTRO_HIT, 0.8)
    for i in range(7):  # KARACHI typed on
        place(s, key_click(), E.OUTRO_HIT + 0.25 + i * 0.07, 0.45, pan=-0.2 + i * 0.06)
    return s


def main():
    music = score() + percussion()
    t = np.arange(N) / SR
    duck = np.ones(N)
    for th in (E.BRAND_HIT, E.FREEZE_HIT, E.OUTRO_HIT):
        duck -= 0.4 * np.exp(-np.clip(t - th, 0, None) * 3) * (t >= th)
    # time-stop on the freeze: music muffles for 0.4 s
    fz = (t >= E.FREEZE_HIT) & (t < E.FREEZE_HIT + 0.45)
    muff = lp(music, 500)
    music[fz] = muff[fz] * 0.8
    mix = music * duck[:, None] + sfx()
    mix = hp(mix, 25)
    mix *= np.clip((E.TOTAL - t) / 0.7, 0, 1)[:, None]
    mix /= np.abs(mix).max()
    mix = np.tanh(mix * 1.4) / np.tanh(1.4) * 0.9
    wavfile.write(sys.argv[1], SR, mix.astype(np.float32))
    print("wrote", sys.argv[1], round(E.TOTAL, 2))


if __name__ == "__main__":
    main()
