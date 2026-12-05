"""Score for v3 "AMBER CIRCUIT": 100 BPM E-minor orchestral hybrid.
Staccato string ostinato, brass stabs, choir pad, taiko/toms, timpani rolls. Every cut is on a beat and the
music itself marks it (tom accents on beat cuts, brass + taiko hits on section downbeats). No whooshes, no noise risers.
usage: python3 render_audio.py OUT.wav"""
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

import edit as E

SR = 48000
N = int(E.TOTAL * SR)
B = E.BEAT
BAR = E.BAR
rng = np.random.default_rng(33)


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


def reverb(x, decay=2.5, wet=0.3):
    n = int(decay * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal((n, 2)) * np.exp(-t * 6.9 / decay)[:, None]
    ir = lp(ir, 6000)
    ir /= np.sqrt((ir ** 2).sum(0))
    if x.ndim == 1:
        x = np.stack([x, x], 1)
    y = np.stack([fftconvolve(x[:, c], ir[:, c])[: len(x)] for c in range(2)], 1)
    return x * (1 - wet) + y * wet


def saw(f, t, ph=0.0):
    p = (np.cumsum(np.broadcast_to(f, t.shape)) / SR + ph) % 1
    return 2 * p - 1


# ---------------------------------------------------------------- instruments

def stacc(m, d=0.16, bright=1.0):
    """Staccato string section note."""
    t = tt(d + 0.08)
    s = 0
    for det in (-0.08, 0.0, 0.07):
        s = s + saw(mtof(m + det), t, rng.random())
    env = np.minimum(1, t / 0.006) * np.exp(-t * 18)
    return lp(s * env, 1400 + 1600 * bright) * 0.05


def brass(ms, d=1.2, g=1.0):
    t = tt(d)
    s = np.zeros(len(t))
    for m in ms:
        for det in (-0.06, 0.05):
            s += saw(mtof(m + det), t, rng.random())
    env = np.minimum(1, t / 0.02) * np.exp(-t * 1.6)
    bright = lp(s, 2600)
    dark = lp(s, 600)
    k = np.exp(-t * 6)
    out = (bright * k + dark * (1 - k)) * env
    return np.tanh(out * 0.35) * 0.4 * g


def choir(ms, d, att=0.8):
    t = tt(d)
    vib = 1 + 0.004 * np.sin(2 * np.pi * 5.0 * t)
    s = np.zeros(len(t))
    for m in ms:
        for det in (-0.1, 0.0, 0.1):
            s += saw(mtof(m + det) * vib, t, rng.random())
    form = bp(s, 600, 1100) * 1.0 + bp(s, 1100, 1350) * 0.5 + bp(s, 2400, 2800) * 0.25
    env = np.minimum(1, t / att) * np.minimum(1, np.clip(d - t, 0, None) / 0.6)
    return np.stack([form, np.roll(form, 300)], 1) * env[:, None] * 0.05


def low_strings(m, d):
    t = tt(d)
    s = saw(mtof(m), t) + saw(mtof(m + 12) * 1.002, t) * 0.5
    env = np.minimum(1, t / 0.4) * np.minimum(1, np.clip(d - t, 0, None) / 0.4)
    return lp(s * env, 700) * 0.09


def taiko(g=1.0, size=1.0):
    t = tt(1.4)
    f = 48 + 75 * np.exp(-t * 16)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 4.5 / size)
    skin = lp(rng.standard_normal(len(t)), 1000) * np.exp(-t * 30) * 0.5
    return np.tanh((body + skin) * 1.6) * 0.8 * g


def tom(pitch=110):
    t = tt(0.6)
    f = pitch * (0.75 + 0.5 * np.exp(-t * 20))
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9)
    s += lp(rng.standard_normal(len(t)), 2500) * np.exp(-t * 45) * 0.3
    return s * 0.55


def snare():
    t = tt(0.3)
    s = bp(rng.standard_normal(len(t)), 1200, 7000) * np.exp(-t * 22) * 0.5
    s += np.sin(2 * np.pi * 190 * t) * np.exp(-t * 30) * 0.4
    return s * 0.5


def timpani(m=40, d=1.8):
    t = tt(d)
    f = mtof(m) * (1 + 0.04 * np.exp(-t * 8))
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.4 * np.sin(2 * np.pi * np.cumsum(f * 1.5) / SR)
    s = s * np.exp(-t * 2.2) + lp(rng.standard_normal(len(t)), 600) * np.exp(-t * 40) * 0.3
    return s * 0.45


def crash(g=1.0):
    t = tt(2.5)
    s = hp(rng.standard_normal(len(t)), 3500) * np.exp(-t * 2.2)
    return lp(s, 9000) * 0.09 * g


def sub(d=2.0):
    t = tt(d)
    f = 42 * np.exp(-t * 0.8) + 30
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 1.8) * 0.75


def bell(m=88, d=2.5):
    t = tt(d)
    f0 = mtof(m)
    s = sum(a * np.sin(2 * np.pi * f0 * r * t) * np.exp(-t * dk)
            for r, a, dk in ((1, 1, 1.4), (2.76, 0.45, 2.4), (5.4, 0.2, 3.8)))
    return s * np.minimum(1, t / 0.002) * 0.1


# ---------------------------------------------------------------- arrangement

# E minor: Em  C  G  D  (bar chords, low voicings for brass)
CH = [(52, 55, 59), (48, 52, 55), (55, 59, 62), (50, 54, 57)]
ROOT = [40, 36, 43, 38]
SECT = [b * B for b in E.SECTION_BEATS]      # section downbeats (hits)
CUTS = [s["t0"] for s in E.SHOTS[1:]]
OUTRO = E.SHOTS[-1]["t0"]
HIT = E.LOGO_HIT
BREAK = (36 * B, 40 * B)                      # blank-feed breakdown (half-time)


def chord_i(t):
    return int(t // BAR) % 4


def strings_bus():
    s = buf()
    # intro: low drone + choir, then the ostinato from the first section hit
    place(s, low_strings(40, BAR * 2 + 0.3), 0.0, 1.0)
    place(s, choir((52, 59, 64), BAR * 2 + 0.2, att=1.2), 0.0, 0.8)
    t = SECT[0]
    i = 0
    pat = (0, 0, 1, 0, 2, 0, 1, 0, 0, 0, 1, 0, 2, 1, 2, 1)
    while t < OUTRO - 1e-6:
        ci = chord_i(t)
        m = CH[ci][pat[i % 16] % 3] - 12 + (12 if t >= 12 * B and not (BREAK[0] <= t < BREAK[1]) else 0)
        gate = 0.5 if BREAK[0] <= t < BREAK[1] and i % 2 else 1.0
        if not (BREAK[0] <= t < BREAK[1] and i % 2):
            place(s, stacc(m, bright=0.6 + 0.4 * (t > 20 * B)), t, gate, pan=-0.35 if i % 2 else 0.35)
        i += 1
        t += B / 4
    # sustained low strings + choir per bar under the ostinato
    for bar in range(2, 11):
        t0 = bar * BAR
        place(s, low_strings(ROOT[bar % 4] - 12 + 12, BAR + 0.2), t0, 0.8)
        place(s, choir(CH[bar % 4], BAR + 0.3, att=0.5), t0, 0.55 if bar < 5 else 0.75)
    # outro: big choir swell into the logo hit, then held tonic
    place(s, choir((50, 54, 57, 62), HIT - OUTRO + 0.2, att=HIT - OUTRO), OUTRO, 1.0)
    place(s, low_strings(38, HIT - OUTRO + 0.1), OUTRO, 1.0)
    place(s, choir((52, 55, 59, 64), E.TOTAL - HIT, att=0.05), HIT, 1.1)
    place(s, low_strings(40, E.TOTAL - HIT), HIT, 1.2)
    return reverb(s, 2.2, 0.28)


def brass_bus():
    s = buf()
    place(s, brass((40, 47, 52), 1.6, 0.8), E.TITLE_LOCK)       # intro title lock
    for t in SECT[:-1]:
        ci = chord_i(t)
        place(s, brass(tuple(m - 12 for m in CH[ci]), 1.8, 1.0), t)
    # stabs on the off-beat pushes inside each section
    for bar in range(2, 11):
        t = bar * BAR + 2.5 * B
        if BREAK[0] <= t < BREAK[1]:
            continue
        ci = chord_i(t)
        place(s, brass(tuple(m - 12 for m in CH[ci]), 0.35, 0.55), t)
    place(s, brass((28, 40, 47, 52, 55), 3.5, 1.3), HIT)        # final logo
    return reverb(s, 2.0, 0.25)


def drums_bus():
    s = buf()
    # intro: timpani roll crescendo into the first section hit
    n = 24
    for k in range(n):
        t = SECT[0] - BAR * 0.9 + k * (BAR * 0.9 / n)
        place(s, timpani(40, 0.6), t, 0.15 + 0.6 * (k / n) ** 2)
    place(s, taiko(0.7), E.TITLE_LOCK)
    # groove: taiko on 1 and the "and" of 2, toms on 3, snare on 2/4 from the 3rd section on
    t = SECT[0]
    b = 0
    while t < OUTRO - 1e-6:
        brk = BREAK[0] <= t < BREAK[1]
        pos = b % 4
        if pos == 0:
            place(s, taiko(1.0 if not brk else 0.6), t)
        if pos == 1 and not brk:
            place(s, taiko(0.45, 0.6), t + B / 2)
        if pos == 2 and not brk:
            place(s, tom(95), t, 0.7, pan=0.3)
        if pos in (1, 3) and t >= 12 * B and not brk:
            place(s, snare(), t, 0.7)
        b += 1
        t += B
    # every beat-cut gets a tom accent so the cut "lands" in the music
    for i, c in enumerate(CUTS):
        if c in SECT or c >= OUTRO:
            continue
        place(s, tom(130 + 20 * (i % 3)), c, 0.9, pan=-0.3 + 0.3 * (i % 3))
    # foil montage (beats 22-25): tom run
    for k in range(8):
        place(s, tom(160 - k * 9), 21 * B + k * B / 2, 0.5 + 0.05 * k, pan=-0.5 + k * 0.14)
    # section hits: taiko stack + crash + sub
    for t in SECT[1:-1]:
        place(s, taiko(1.3, 1.4), t)
        place(s, crash(0.8), t, pan=0.2)
        place(s, sub(1.4), t, 0.6)
    place(s, taiko(1.3, 1.4), SECT[0])
    place(s, crash(1.0), SECT[0])
    place(s, sub(1.6), SECT[0], 0.8)
    # outro: timpani roll into the logo, then the big one
    for k in range(32):
        t = HIT - BAR + k * (BAR / 32)
        place(s, timpani(40, 0.5), t, 0.1 + 0.7 * (k / 32) ** 2.2)
    place(s, taiko(1.6, 1.8), HIT)
    place(s, taiko(1.0, 1.5), HIT + 0.012)
    place(s, crash(1.4), HIT)
    place(s, sub(3.0), HIT, 1.0)
    place(s, bell(88, 3.0), HIT + 0.02, 1.0)
    return reverb(s, 1.6, 0.22)


def main():
    d = drums_bus()
    d = np.tanh(d * 0.9) / 0.9  # tame drum peaks so the orchestra carries the track
    mix = strings_bus() * 3.2 + brass_bus() * 2.0 + d * 0.5
    t = np.arange(N) / SR
    mix = hp(mix, 28)
    mix *= np.clip((E.TOTAL - t) / 0.8, 0, 1)[:, None]
    mix /= np.abs(mix).max()
    mix = np.tanh(mix * 1.5) / np.tanh(1.5) * 0.9
    wavfile.write(sys.argv[1], SR, mix.astype(np.float32))
    print("wrote", sys.argv[1], round(E.TOTAL, 2))


if __name__ == "__main__":
    main()
