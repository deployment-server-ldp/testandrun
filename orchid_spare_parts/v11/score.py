#!/usr/bin/env python3
"""Original score for Orchid spot #10 "Tiles": 90 BPM, F minor, dark hybrid trap / orchestral.
Gliding 808 bass, punchy kick, claps, trap hats with rolls, staccato string ostinato, choir pad,
dark piano motif, low brass "braam" + sub on the process words, a light tick on every cut, and a
string run that rides the logo's tile build. No whooshes or risers.
usage: score.py OUT.wav"""
import sys, wave
import numpy as np

SR = 48000
BEAT = 60 / 90
BAR = 4 * BEAT
CUT_BEATS = [0, 7, 12, 17, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 45, 46, 48, 50, 52, 54,
             56, 58, 60, 62, 64, 66, 68, 70, 72, 74]
CHAP_BEATS = [0, 17, 44, 58, 68]  # CAD DESIGN, CNC MILLING, GROOVING, DETAILING, FINISHED
END = 76 * BEAT
DUR = 84 * BEAT
N = int(SR * DUR)
rng = np.random.default_rng(90)
DRY = np.zeros((2, N), np.float32); DRUM = np.zeros((2, N), np.float32); REV = np.zeros((2, N), np.float32)


def hz(m): return 440.0 * 2 ** ((m - 69) / 12)
def tt(n): return np.arange(n, dtype=np.float32) / SR


def add(sig, t0, g=1.0, pan=0.0, rev=0.2, bus=None):
    i = int(round(t0 * SR))
    if i >= N or i < 0: return
    sig = sig[:N - i] * g
    lr = (np.sqrt(0.5 * (1 - pan)), np.sqrt(0.5 * (1 + pan)))
    b = DRUM if bus == "drum" else DRY
    for c in range(2):
        b[c, i:i + len(sig)] += sig * lr[c]
        REV[c, i:i + len(sig)] += sig * lr[c] * rev


def filt(x, lo=None, hi=None, bp=None):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR); m = np.ones_like(f)
    if hi: m /= np.sqrt(1 + (f / hi) ** 4)
    if lo: m /= np.sqrt(1 + (lo / np.maximum(f, 1e-3)) ** 4)
    if bp: m *= sum(g / (1 + ((f - fc) / bw) ** 2) for fc, bw, g in bp)
    return np.fft.irfft(X * m, len(x)).astype(np.float32)


def saw(f, n, harm=30, det=0.0, vib=0.0):
    t = tt(n); f = f * 2 ** (det / 1200); o = np.zeros(n, np.float32); ph = rng.uniform(0, 6)
    fm = f * (1 + vib * np.sin(2 * np.pi * 5.3 * t) * np.minimum(1, t / 0.5))
    phase = 2 * np.pi * np.cumsum(fm) / SR
    for h in range(1, harm + 1):
        if f * h > 15000: break
        o += np.sin(h * phase + ph * h) / h
    return o * 0.6


def onepole(x, cutoff):
    a = np.exp(-2 * np.pi * np.asarray(cutoff, np.float32) / SR) * np.ones(len(x), np.float32)
    y = np.zeros_like(x); s = 0.0
    for i in range(len(x)):
        s = a[i] * s + (1 - a[i]) * x[i]; y[i] = s
    return y


# ------------------------------------------------------------- instruments
def b808(t0, m, dur, g=0.5, glide_from=None):
    n = int(dur * SR); t = tt(n)
    f = np.full(n, hz(m), np.float32)
    if glide_from is not None:
        f = hz(m) + (hz(glide_from) - hz(m)) * np.exp(-t * 18)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 1.2) * np.minimum(1, t / 0.004) * np.minimum(1, (dur - t) / 0.03)
    add(np.tanh(s * 2.2).astype(np.float32) * 0.6, t0, g, 0, 0.0)


def kick(t0, g=0.8):
    n = int(0.3 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(55 + 120 * np.exp(-t * 45)) / SR) * np.exp(-t * 12)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=1500, hi=7000) * np.exp(-t * 200) * 0.3
    add(np.tanh(s * 1.6), t0, g, 0, 0.0, bus="drum")


def clap(t0, g=0.35):
    n = int(0.35 * SR); t = tt(n); s = np.zeros(n, np.float32)
    nz = filt(rng.normal(0, 1, n).astype(np.float32), lo=900, hi=8000)
    for k, d in enumerate((0, 0.008, 0.017, 0.026)):
        i = int(d * SR); s[i:] += nz[:n - i] * np.exp(-t[:n - i] * (70 if k < 3 else 14))
    add(s * 0.6, t0, g, 0.05, 0.35, bus="drum")


def hat(t0, g=0.05, pan=None):
    n = int(0.04 * SR); t = tt(n)
    add(filt(rng.normal(0, 1, n).astype(np.float32), lo=8000, hi=15000) * np.exp(-t * 110), t0, g,
        rng.uniform(-0.3, 0.3) if pan is None else pan, 0.03, bus="drum")


def stacc(t0, m, g=0.09, pan=0.0):
    n = int(0.17 * SR); t = tt(n)
    s = saw(hz(m), n, 24, -7) + saw(hz(m), n, 24, 7)
    add(filt(s, lo=70, hi=2400) * np.minimum(1, t / 0.006) * np.exp(-t * 16), t0, g, pan, 0.3)


def choir(t0, notes, dur, g=0.12, att=0.8):
    n = int(dur * SR); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-9, 0, 9): s += saw(hz(m), n, 24, d, 0.004)
    t = tt(n); e = np.minimum(1, t / att) * np.minimum(1, (dur - t) / 0.5)
    s = filt(s, bp=[(650, 160, 1.0), (1100, 220, 0.6), (2600, 400, 0.15)]) / (3 * len(notes)) * e
    add(s * 2.5, t0, g, -0.4, 0.6); add(np.roll(s, 800) * 2.5, t0, g, 0.4, 0.6)


def piano(t0, m, g=0.15, dur=2.4, pan=0.0):
    n = int(dur * SR); t = tt(n); f = hz(m); s = np.zeros(n, np.float32)
    for h, a in ((1, 1.0), (2, 0.4), (3, 0.18), (4, 0.08)):
        s += a * np.sin(2 * np.pi * f * h * np.sqrt(1 + 0.0004 * h * h) * t) * np.exp(-t * (1.0 + 0.8 * h))
    s *= np.minimum(1, t / 0.003) * np.minimum(1, (dur - t) / 0.08)
    add(filt(s, hi=4200), t0, g, pan, 0.5)


def tick(t0, m, g=0.06, pan=0.0):
    n = int(0.25 * SR); t = tt(n); f = hz(m)
    s = (np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * f * 2.76 * t)) * np.exp(-t * 22)
    add(s.astype(np.float32), t0, g, pan, 0.35)


def braam(t0, g=1.0, root=29):
    n = int(2.2 * SR); t = tt(n); s = np.zeros(n, np.float32)
    for m in (root, root + 12, root + 19):
        for d in (-12, 0, 12): s += saw(hz(m), n, 30, d)
    s /= 9
    y = onepole(s, 250 + 1800 * np.exp(-t * 3.5))
    add(np.tanh(y * np.minimum(1, t / 0.03) * np.exp(-t * 1.3) * 3.5) * 0.5, t0, 0.42 * g, 0, 0.4)
    sb = np.sin(2 * np.pi * np.cumsum(30 + 55 * np.exp(-t * 9)) / SR) * np.exp(-t * 1.6)
    add(np.tanh(sb * 1.4).astype(np.float32), t0, 0.7 * g, 0, 0.05)
    k = int(0.8 * SR); tk = tt(k)
    lowhit = np.sin(2 * np.pi * np.cumsum(hz(36) * (1 + 0.6 * np.exp(-tk * 25))) / SR) * np.exp(-tk * 5)
    lowhit += filt(rng.normal(0, 1, k).astype(np.float32), lo=80, hi=1500) * np.exp(-tk * 30) * 0.5
    add(np.tanh(lowhit * 1.5).astype(np.float32), t0, 0.6 * g, 0, 0.35, bus="drum")


# ------------------------------------------------------------- arrangement (Fm - Db - Ab - Eb)
PROG = [(29, [60, 63, 65, 68]), (25, [61, 65, 68, 72]), (32, [60, 63, 68, 72]), (27, [58, 63, 67, 70])]
MILL = CHAP_BEATS[1] * BEAT
FIN = CHAP_BEATS[4] * BEAT

nb = int(np.ceil(END / BAR))
prev = None
for b in range(nb):
    t0 = b * BAR
    root, ch = PROG[b % 4]
    choir(t0, [ch[0] - 12, ch[1] - 12, ch[2] - 12], min(BAR + 0.2, END - t0 + 0.1), 0.09 if t0 < FIN else 0.13)
    if t0 >= 2 * BEAT:
        # 808 pattern: 1, the "and" of 2, and 4 with a glide back to the root
        for off, du, gl in ((0, 1.6, prev), (1.75, 0.7, None), (2.5, 1.4, None)):
            tb = t0 + off * BEAT
            if tb >= END - 1.5 * BEAT: break
            b808(tb, root + 12 if off == 1.75 else root, du * BEAT, 0.5, root + 12 if off == 2.5 else gl)
    prev = root
    if t0 >= MILL:
        for k in range(8):
            tk = t0 + k * BEAT / 2
            if tk >= END - 1.5 * BEAT: break
            stacc(tk, ch[(0, 2, 1, 3, 2, 1, 3, 2)[k]] - 12, 0.08 if t0 < FIN else 0.06, (-0.3, 0.3)[k % 2])

# intro piano motif over CAD DESIGN
for off, m in [(0, 72), (1, 75), (2, 77), (3, 75), (4, 80), (5, 79), (6, 77), (7, 75), (8, 72), (10, 75), (12, 77), (14, 72)]:
    piano(off * BEAT, m - 12, 0.13, 2.0, 0.15)

# drums
for beat in range(0, 76):
    tb = beat * BEAT
    if tb >= END - 2 * BEAT: break
    pos = beat % 4
    fin = tb >= FIN
    if beat < 4:
        hat(tb + BEAT / 2, 0.025); continue
    if pos == 0 or (pos == 2 and beat % 8 == 6): kick(tb, 0.8)
    if pos in (1, 3) and beat >= 8: clap(tb, 0.3 if not fin else 0.24)
    if beat >= 8:
        if beat % 8 == 7 and not fin:  # hat roll: 16th triplets
            for k in range(6): hat(tb + k * BEAT / 6, 0.03 + 0.006 * k)
        else:
            for k in range(2 if fin else 4): hat(tb + k * BEAT / (2 if fin else 4), 0.05 if k % 2 == 0 else 0.03)
    else:
        hat(tb + BEAT / 2, 0.03)
# lead-in to the logo: triplet kicks + claps, no riser
for k in range(6):
    kick(END - 2 * BEAT + k * BEAT / 3, 0.4 + 0.06 * k)
clap(END - BEAT, 0.3); clap(END - BEAT / 2, 0.32)

# FINISHED: piano melody over the choir
for off, m in [(0, 80), (1, 79), (1.5, 77), (2, 75), (3, 77), (4, 72), (5, 75), (6, 77), (7, 79)]:
    piano(FIN + off * BEAT, m, 0.12, 2.0, -0.15)

# a light tick on every cut; process words get the braam
for cb in CUT_BEATS:
    root, ch = PROG[int(cb * BEAT // BAR + 1e-6) % 4]
    if cb in CHAP_BEATS:
        braam(cb * BEAT, 0.7 if cb == 0 else 0.9, root)
    else:
        tick(cb * BEAT, ch[-1] + 12, 0.055, (-0.25, 0.25)[cb % 2])

# logo: braam, Fm(add9) choir and strings, string run riding the tile build, piano on the bar, tick on the glint
braam(END, 1.15, 29)
choir(END, [53, 60, 63, 67, 68], DUR - END, 0.2, 0.3)
for k, m in enumerate([65, 67, 68, 72, 75, 77, 79, 80]):
    stacc(END + 0.6 + k * 0.11, m, 0.07, -0.5 + k * 0.14)
piano(END + 1.4, 65, 0.16, 3.0); piano(END + 1.4, 77, 0.1, 3.0)
tick(END + 2.6, 89, 0.06); piano(END + 2.6, 84, 0.06, 2.0)


# ------------------------------------------------------------- mix
def reverb(x, sec=2.6, seed=0):
    r = np.random.default_rng(seed); n = int(sec * SR); t = tt(n)
    ir = filt(r.normal(0, 1, n).astype(np.float32) * np.exp(-t * 6.9 / sec), lo=200, hi=6000)
    ir[:int(0.015 * SR)] = 0
    m = len(x) + n
    return (np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)] / np.sqrt((ir ** 2).sum())).astype(np.float32)


duck = np.ones(N, np.float32)
for beat in range(4, 76, 4):
    i = int(beat * BEAT * SR); n = int(BEAT * SR)
    seg = 1 - 0.3 * np.exp(-np.arange(min(n, N - i)) / (0.1 * SR))
    duck[i:i + len(seg)] = np.minimum(duck[i:i + len(seg)], seg)
drums = np.stack([np.tanh(c * 1.25) for c in DRUM])
mix = DRY * duck + drums + np.stack([reverb(REV[0], seed=1), reverb(REV[1], seed=2)]) * 0.27
mix = np.stack([filt(c, lo=26, hi=16500) for c in mix])
mix /= np.abs(mix).max() + 1e-9
mix = np.tanh(mix * 1.5) / np.tanh(1.5)
fade = np.ones(N, np.float32); nf = int(0.7 * SR); fade[-nf:] = np.linspace(1, 0, nf) ** 2
fade[:int(0.01 * SR)] = np.linspace(0, 1, int(0.01 * SR))
mix = mix * fade / np.abs(mix).max() * 0.89
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype(np.int16).tobytes())
print("wrote", sys.argv[1], f"{DUR:.3f}s")
