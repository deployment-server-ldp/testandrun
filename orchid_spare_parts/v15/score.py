#!/usr/bin/env python3
"""Original score for Orchid spot #14 "Wrap": 100 BPM in 3/4, D major, warm cinematic waltz-pulse.
One bar per shot. Felt-piano ostinato in 8ths, cello and viola lines, soft low drum on the
downbeat with a "tick-tock" (rim + shaker) on beats 2 and 3, a harp-like pluck and a
glockenspiel melody in the last section. Each section change (the film-wrap transitions)
gets a low boom + full-orchestra chord hit; the logo gets a final hit and a held chord.
No whooshes or risers.
usage: score.py OUT.wav"""
import sys, wave
import numpy as np

SR = 48000
BEAT = 60 / 100
BAR = 3 * BEAT
NBARS = 17
SEC_BARS = [2, 9, 13, 15]        # wrapping starts, trolley, rack, packed rack
END = NBARS * BAR
DUR = 20 * BAR
N = int(SR * DUR)
rng = np.random.default_rng(100)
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
    fm = f * (1 + vib * np.sin(2 * np.pi * 5.0 * t) * np.minimum(1, t / 0.5))
    phase = 2 * np.pi * np.cumsum(fm) / SR
    for h in range(1, harm + 1):
        if f * h > 11000: break
        o += np.sin(h * phase + ph * h) / h
    return o * 0.6


# ------------------------------------------------------------- instruments
def felt(t0, m, g=0.09, dur=1.6, pan=0.0):
    n = int(dur * SR); t = tt(n); f = hz(m); s = np.zeros(n, np.float32)
    for h, a in ((1, 1.0), (2, 0.3), (3, 0.1), (4, 0.04)):
        s += a * np.sin(2 * np.pi * f * h * np.sqrt(1 + 0.0003 * h * h) * t) * np.exp(-t * (1.6 + 1.1 * h))
    s *= np.minimum(1, t / 0.008) * np.minimum(1, (dur - t) / 0.1)
    add(filt(s, hi=2600), t0, g, pan, 0.45)


def bowed(t0, m, dur, g=0.06, pan=0.0, att=0.25, hi=2400):
    n = int(dur * SR); t = tt(n)
    s = saw(hz(m), n, 28, -5, 0.005) + saw(hz(m), n, 28, 5, 0.005)
    s = filt(s, lo=60, hi=hi, bp=[(hz(m) * 3, 300, 0.4), (1200, 500, 0.5), (300, 200, 1.0)])
    s *= np.minimum(1, t / att) * np.minimum(1, (dur - t) / 0.3)
    add(s * 0.5, t0, g, pan, 0.5)


def pluck(t0, m, g=0.05, pan=0.0):
    n = int(1.2 * SR); t = tt(n); f = hz(m)
    s = (np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t) * np.exp(-t * 6)) * np.exp(-t * 3.5)
    add((s * np.minimum(1, t / 0.002)).astype(np.float32), t0, g, pan, 0.5)


def glock(t0, m, g=0.05, pan=0.0):
    n = int(2.0 * SR); t = tt(n); f = hz(m)
    s = np.sin(2 * np.pi * f * t) * np.exp(-t * 2.2) + 0.25 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t * 6)
    add((s * np.minimum(1, t / 0.001)).astype(np.float32), t0, g, pan, 0.6)


def lowdrum(t0, g=0.6):
    n = int(0.9 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(52 + 45 * np.exp(-t * 20)) / SR) * np.exp(-t * 5.5)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=100, hi=1500) * np.exp(-t * 35) * 0.3
    add(np.tanh(s * 1.5).astype(np.float32), t0, g, 0, 0.25, bus="drum")


def rim(t0, g=0.05, pan=0.25):
    n = int(0.08 * SR); t = tt(n)
    s = (np.sin(2 * np.pi * 1500 * t) * 0.5 + filt(rng.normal(0, 1, n).astype(np.float32), lo=2500, hi=8000)) * np.exp(-t * 100)
    add(s.astype(np.float32), t0, g, pan, 0.3, bus="drum")


def shaker(t0, g=0.02, pan=-0.3):
    n = int(0.09 * SR); t = tt(n)
    s = filt(rng.normal(0, 1, n).astype(np.float32), lo=5000, hi=11000) * np.minimum(1, t / 0.02) * np.exp(-t * 45)
    add(s, t0, g, pan, 0.05, bus="drum")


def boom(t0, g=1.0):
    n = int(2.4 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(30 + 50 * np.exp(-t * 8)) / SR) * np.exp(-t * 1.5)
    add(np.tanh(s * 1.6).astype(np.float32), t0, 0.75 * g, 0, 0.1, bus="drum")
    k = int(1.2 * SR); tk = tt(k)
    body = filt(rng.normal(0, 1, k).astype(np.float32), lo=60, hi=1200) * np.exp(-tk * 12)
    tom = np.sin(2 * np.pi * np.cumsum(65 + 40 * np.exp(-tk * 15)) / SR) * np.exp(-tk * 4)
    add(np.tanh((tom + body * 0.6) * 1.5).astype(np.float32) * 0.5, t0, g, 0, 0.5, bus="drum")


def orch_hit(t0, notes, g=0.12):
    for k, m in enumerate(notes):
        bowed(t0, m, 1.6, g, (-0.5, 0.5)[k % 2] * 0.6, att=0.01, hi=3500)
    n = int(1.0 * SR); t = tt(n); s = np.zeros(n, np.float32)
    for m in notes[-3:]:
        s += saw(hz(m), n, 30, 4)
    env = np.minimum(1, t / 0.015) * np.exp(-t * 3)
    add(np.tanh(filt(s, hi=2800) * env * 0.8).astype(np.float32), t0, g * 0.7, 0, 0.5)


# ------------------------------------------------------------- arrangement: D - Bm - G - A (one bar each)
PROG = [(38, [62, 66, 69]), (35, [59, 62, 66]), (31, [59, 62, 67]), (33, [61, 64, 69])]
S1, S2, S3, S4 = SEC_BARS

for bar in range(NBARS):
    t0 = bar * BAR
    root, ch = PROG[bar % 4]
    # felt-piano ostinato: 6 eighths per bar, root-fifth-chord shape
    pat = [root + 24, ch[1], ch[2], ch[0] + 12, ch[2], ch[1]]
    for k, m in enumerate(pat):
        felt(t0 + k * BEAT / 2, m, (0.1 if k == 0 else 0.07) * (1.15 if bar >= S2 else 1), 1.4, (-0.2, 0.2)[k % 2])
    # cello on the root from the first section, viola line on top from the second
    bowed(t0, root, BAR + 0.15, 0.06 if bar < S1 else 0.08 if bar < S3 else 0.1, -0.2, 0.15 if bar == 0 else 0.25)
    if bar >= S2: bowed(t0, ch[0] - 12 + 12, BAR + 0.15, 0.05, 0.3)
    # drums: low drum on 1, tick-tock on 2 and 3; from section 2 add shaker 8ths and a pickup drum
    lowdrum(t0, 0.4 if bar < S1 else 0.55 if bar < S2 else 0.7)
    if bar >= S1:
        rim(t0 + BEAT, 0.05); rim(t0 + 2 * BEAT, 0.045, -0.25)
    if bar >= S2:
        for k in range(6): shaker(t0 + k * BEAT / 2, 0.022 if k % 2 == 0 else 0.014, (-0.3, 0.3)[k % 2])
        lowdrum(t0 + 2.5 * BEAT, 0.3)
    # harp plucks from section 3
    if bar >= S3:
        for k, m in enumerate([ch[0] + 12, ch[1] + 12, ch[2] + 12]):
            pluck(t0 + k * BEAT, m, 0.05, (-0.4, 0, 0.4)[k])

# glockenspiel melody over the packed rack (last section) and an answering phrase before it
mel = [(0, 81), (1, 78), (2, 76), (3, 78), (4, 74), (5, 73), (6, 74)]
for off, m in mel:
    glock(S4 * BAR + off * BEAT, m, 0.05)
for off, m in [(0, 78), (1.5, 76), (2, 74)]:
    glock(S3 * BAR + off * BEAT, m, 0.035, 0.3)

# section hits
for b in SEC_BARS:
    root, ch = PROG[b % 4]
    boom(b * BAR, 1.0)
    orch_hit(b * BAR, [root, root + 12, ch[0], ch[1], ch[2]], 0.1)

# last bar before the logo: low drum triplet-ish pickup on beat 3, no riser
lowdrum(END - BEAT, 0.5); lowdrum(END - BEAT / 2, 0.6)

# logo
boom(END, 1.2)
orch_hit(END, [38, 50, 62, 66, 69, 74], 0.13)
bowed(END, 38, DUR - END, 0.1, -0.2, 0.3)
bowed(END, 62, DUR - END, 0.05, 0.3, 0.6); bowed(END, 66, DUR - END, 0.04, -0.3, 0.6)
felt(END + 0.6, 74, 0.1, 3.0); felt(END + 0.6, 62, 0.08, 3.0)
glock(END + 1.3, 86, 0.05); glock(END + 2.3, 90, 0.035, 0.3)


# ------------------------------------------------------------- mix
def reverb(x, sec=2.8, seed=0):
    r = np.random.default_rng(seed); n = int(sec * SR); t = tt(n)
    ir = filt(r.normal(0, 1, n).astype(np.float32) * np.exp(-t * 6.9 / sec), lo=200, hi=6000)
    ir[:int(0.02 * SR)] = 0
    m = len(x) + n
    return (np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)] / np.sqrt((ir ** 2).sum())).astype(np.float32)


drums = np.stack([np.tanh(c * 1.2) for c in DRUM])
mix = DRY + drums + np.stack([reverb(REV[0], seed=1), reverb(REV[1], seed=2)]) * 0.3
mix = np.stack([filt(c, lo=28, hi=15500) for c in mix])
mix /= np.abs(mix).max() + 1e-9
mix = np.tanh(mix * 2.2) / np.tanh(2.2)
fade = np.ones(N, np.float32); nf = int(0.8 * SR); fade[-nf:] = np.linspace(1, 0, nf) ** 2
fade[:int(0.01 * SR)] = np.linspace(0, 1, int(0.01 * SR))
mix = mix * fade / np.abs(mix).max() * 0.89
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype(np.int16).tobytes())
print("wrote", sys.argv[1], f"{DUR:.3f}s")
