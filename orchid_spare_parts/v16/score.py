#!/usr/bin/env python3
"""Original score for Orchid spot #15 "Angle": 130 BPM, A minor, future garage.
Swung 2-step drums (kick on 1 and the late "and" of 3, clap on 2 and 4), shuffled 16th hats,
a wobbling detuned sub, airy pad, plucked chord stabs, pitched "vocal chop" blips (formant
filtered), and on each section change a sub drop + metal clang. The intro over the CAD shots
is drums-light; the full groove arrives with the machine. No whooshes or risers.
usage: score.py OUT.wav"""
import sys, wave
import numpy as np

SR = 48000
BEAT = 60 / 130
CUT_BEATS = [0, 10, 14, 16, 22, 28, 32, 38, 44, 48, 50, 56, 62]
SEC_BEATS = [16, 48, 56]          # machine, part in vise, part in hand
ENDB = 64
END = ENDB * BEAT
DUR = 76 * BEAT
N = int(SR * DUR)
SW = 0.17                          # swing amount for off 16ths (fraction of a 16th)
rng = np.random.default_rng(130)
DRY = np.zeros((2, N), np.float32); DRUM = np.zeros((2, N), np.float32); REV = np.zeros((2, N), np.float32)
BASS = np.zeros((2, N), np.float32)


def hz(m): return 440.0 * 2 ** ((m - 69) / 12)
def tt(n): return np.arange(n, dtype=np.float32) / SR
def bt(b): return b * BEAT


def swing(b):
    k = round((b % 1) * 4)
    return b + (SW / 4 if k in (1, 3) else 0)


def add(sig, t0, g=1.0, pan=0.0, rev=0.2, bus=None):
    i = int(round(t0 * SR))
    if i >= N or i < 0: return
    sig = sig[:N - i] * g
    lr = (np.sqrt(0.5 * (1 - pan)), np.sqrt(0.5 * (1 + pan)))
    b = DRUM if bus == "drum" else BASS if bus == "bass" else DRY
    for c in range(2):
        b[c, i:i + len(sig)] += sig * lr[c]
        REV[c, i:i + len(sig)] += sig * lr[c] * rev


def filt(x, lo=None, hi=None, bp=None):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR); m = np.ones_like(f)
    if hi: m /= np.sqrt(1 + (f / hi) ** 4)
    if lo: m /= np.sqrt(1 + (lo / np.maximum(f, 1e-3)) ** 4)
    if bp: m *= sum(g / (1 + ((f - fc) / bw) ** 2) for fc, bw, g in bp)
    return np.fft.irfft(X * m, len(x)).astype(np.float32)


def saw(f, n, harm=30, det=0.0):
    t = tt(n); f = f * 2 ** (det / 1200); o = np.zeros(n, np.float32); ph = rng.uniform(0, 6)
    for h in range(1, harm + 1):
        if f * h > 12000: break
        o += np.sin(2 * np.pi * f * h * t + ph * h) / h
    return o * 0.6


# ------------------------------------------------------------- drums
def kick(t0, g=0.85):
    n = int(0.3 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(48 + 120 * np.exp(-t * 40)) / SR) * np.exp(-t * 10)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=2000, hi=8000) * np.exp(-t * 300) * 0.25
    add(np.tanh(s * 1.8), t0, g, 0, 0.0, bus="drum")


def clap(t0, g=0.32):
    n = int(0.35 * SR); t = tt(n); s = np.zeros(n, np.float32)
    nz = filt(rng.normal(0, 1, n).astype(np.float32), lo=1000, hi=7500)
    for k, d in enumerate((0, 0.009, 0.019, 0.028)):
        i = int(d * SR); s[i:] += nz[:n - i] * np.exp(-t[:n - i] * (75 if k < 3 else 12))
    add(s * 0.6, t0, g, 0.05, 0.45, bus="drum")


def rimshot(t0, g=0.07, pan=-0.2):
    n = int(0.07 * SR); t = tt(n)
    s = (np.sin(2 * np.pi * 1750 * t) * 0.6 + filt(rng.normal(0, 1, n).astype(np.float32), lo=2500, hi=9000)) * np.exp(-t * 95)
    add(s.astype(np.float32), t0, g, pan, 0.3, bus="drum")


def hat(t0, g=0.035, pan=0.25):
    n = int(0.04 * SR); t = tt(n)
    add(filt(rng.normal(0, 1, n).astype(np.float32), lo=7000, hi=14000) * np.exp(-t * 110), t0, g, pan, 0.05, bus="drum")


def clang(t0, g=1.0):
    """struck metal angle: inharmonic partials, long ring."""
    n = int(2.2 * SR); t = tt(n); f0 = 330
    s = sum(a * np.sin(2 * np.pi * f0 * r * t + i) * np.exp(-t * d)
            for i, (r, a, d) in enumerate(((1, 1, 2.2), (2.41, 0.7, 3.2), (3.87, 0.5, 4.5), (5.33, 0.35, 6), (8.1, 0.2, 9))))
    s = s * np.minimum(1, t / 0.001) + filt(rng.normal(0, 1, n).astype(np.float32), lo=2000, hi=10000) * np.exp(-t * 70) * 0.5
    add(s.astype(np.float32) * 0.2, t0, g, 0.15, 0.6)


def subdrop(t0, g=1.0):
    n = int(2.0 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(30 + 65 * np.exp(-t * 5)) / SR) * np.exp(-t * 1.6)
    add(np.tanh(s * 1.6).astype(np.float32), t0, 0.75 * g, 0, 0.05, bus="drum")
    k = int(0.5 * SR); tk = tt(k)
    knock = np.sin(2 * np.pi * np.cumsum(90 + 80 * np.exp(-tk * 30)) / SR) * np.exp(-tk * 12)
    add(np.tanh(knock * 1.5).astype(np.float32) * 0.6, t0, g, 0, 0.3, bus="drum")


# ------------------------------------------------------------- tonal
def wsub(t0, m, dur, g=0.3):
    """detuned sub with a slow wobble."""
    n = int(dur * SR); t = tt(n); f = hz(m)
    s = np.sin(2 * np.pi * f * t) + 0.5 * filt(saw(f, n, 12, -10) + saw(f, n, 12, 10), hi=420) * 0.6
    wob = 0.75 + 0.25 * np.sin(2 * np.pi * (130 / 60 / 2) * t)
    s *= wob * np.minimum(1, t / 0.01) * np.minimum(1, (dur - t) / 0.03)
    add(np.tanh(s * 1.2).astype(np.float32), t0, g, 0, 0.0, bus="bass")


def pad(t0, notes, dur, g=0.05, att=0.8):
    n = int(dur * SR); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-11, 0, 11): s += saw(hz(m), n, 20, d)
    t = tt(n)
    s = filt(s, lo=200, hi=1800) / (3 * len(notes))
    s *= np.minimum(1, t / att) * np.minimum(1, (dur - t) / 0.7)
    add(s, t0, g, -0.45, 0.75); add(np.roll(s, 900), t0, g, 0.45, 0.75)


def stab(t0, notes, g=0.05, pan=0.0):
    n = int(0.45 * SR); t = tt(n); s = np.zeros(n, np.float32)
    for m in notes:
        f = hz(m)
        s += (np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t) * np.exp(-t * 14)) * np.exp(-t * 7)
    add((s / len(notes) * np.minimum(1, t / 0.002)).astype(np.float32), t0, g, pan, 0.55)


def chop(t0, m, g=0.05, pan=0.0, vowel=0, dur=0.16):
    """pitched vocal-like blip: saw through two formants."""
    n = int(dur * SR); t = tt(n)
    F = [((700, 1200), (800, 1150)), ((400, 2000), (300, 2300)), ((500, 900), (450, 800))][vowel % 3]
    s = saw(hz(m), n, 30)
    s = filt(s, bp=[(F[0][0], 90, 1.0), (F[0][1], 140, 0.6), (2800, 300, 0.15)])
    s *= np.minimum(1, t / 0.01) * np.minimum(1, (dur - t) / 0.03)
    add(s * 2.5, t0, g, pan, 0.55)


def bell(t0, m, g=0.05, pan=0.0):
    n = int(2.4 * SR); t = tt(n); f = hz(m)
    s = sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-t * d) for r, a, d in ((1, 1, 1.5), (2.76, 0.35, 3.2), (5.4, 0.15, 6)))
    add((s * np.minimum(1, t / 0.002)).astype(np.float32), t0, g, pan, 0.6)


# ------------------------------------------------------------- arrangement: Am9 - Fmaj7 - C - G, one bar each
PROG = [(33, [57, 60, 64, 67, 71]), (29, [57, 60, 64, 65]), (36, [55, 60, 64, 67]), (31, [55, 59, 62, 67])]
MACH, VISE, HAND = SEC_BEATS


def chord_at(b): return PROG[int(b // 4) % 4]


for b0 in range(0, ENDB, 4):
    root, ch = chord_at(b0)
    pad(bt(b0), [m - 12 for m in ch[:4]], bt(4) + 0.4, 0.07 if b0 < 8 else 0.05 if b0 < MACH else 0.06, 0.15 if b0 == 0 else 0.8)
    wsub(bt(b0), root, bt(2.6), 0.18 if b0 < 8 else 0.26 if b0 < MACH else 0.32)
    if b0 >= 8:
        wsub(bt(b0 + 2.75), root + (7 if b0 % 8 == 4 else 3), bt(1.2), 0.22 if b0 < MACH else 0.28)
    # chord stabs on the swung off-beats
    if b0 >= MACH:
        for off in (0.75, 2.5):
            stab(bt(swing(b0 + off)), ch[:4], 0.06, (-0.3, 0.3)[int(off) % 2])
    # vocal chops: little phrase every other bar
    if (b0 // 4) % 2 == 1 or b0 == 0:
        ph = [(0, ch[-1] + 12, 0), (0.75, ch[-2] + 12, 1), (1.5, ch[-1] + 12, 2), (2.5, ch[1] + 12, 0), (3.25, ch[2] + 12, 1)]
        for off, m, v in ph:
            chop(bt(swing(b0 + off)), m, 0.045 if b0 < MACH else 0.055, (-0.35, 0.35)[v % 2], v)

# drums
for b4 in range(0, ENDB * 4):
    b = b4 / 4
    if b >= ENDB - 1: break
    rel = b % 4
    if b < 8:
        if b4 % 2 == 1: hat(bt(swing(b)), 0.025)
        if rel == 0: kick(bt(b), 0.5)
        if rel == 3: rimshot(bt(b), 0.05)
        continue
    if b < MACH:   # light intro groove: rim on 2 and 4, kick on 1
        if rel == 0: kick(bt(b), 0.6)
        if rel in (1, 3): rimshot(bt(b), 0.07)
        if b4 % 2 == 1: hat(bt(swing(b)), 0.028)
        continue
    if rel in (0, 2.75) or (rel == 2.25 and (b // 4) % 2 == 1): kick(bt(swing(b)), 0.85)
    if rel in (1, 3): clap(bt(b), 0.3)
    if rel in (1.75,) and b >= VISE: rimshot(bt(swing(b)), 0.05, 0.3)
    hat(bt(swing(b)), 0.04 if b4 % 2 == 1 else 0.022, (0.25, -0.1)[b4 % 2])
# lead-in to the logo: claps on the last beat, swung, no riser
clap(bt(ENDB - 1), 0.25); clap(bt(swing(ENDB - 0.75)), 0.2); clap(bt(ENDB - 0.5), 0.28); kick(bt(ENDB - 1), 0.7)

# cuts: rim on non-section cuts (every other); sections: sub drop + clang
for i, cb in enumerate(CUT_BEATS):
    if cb in SEC_BEATS:
        subdrop(bt(cb), 1.0); clang(bt(cb), 0.9)
    elif cb and i % 2 == 0:
        rimshot(bt(cb), 0.06, 0.2)

# logo
subdrop(END, 1.2); clang(END, 1.1)
pad(END, [45, 52, 57, 60, 64, 71], DUR - END, 0.09, 0.3)
wsub(END, 33, 3.0, 0.3)
for k, m in enumerate([69, 72, 76, 79, 83]):
    chop(END + 0.7 + k * 0.12, m, 0.05, -0.5 + k * 0.25, k)
bell(END + 1.5, 81, 0.06); bell(END + 1.5, 69, 0.04); bell(END + 2.6, 88, 0.035, 0.3)


# ------------------------------------------------------------- mix
def reverb(x, sec=2.6, seed=0):
    r = np.random.default_rng(seed); n = int(sec * SR); t = tt(n)
    ir = filt(r.normal(0, 1, n).astype(np.float32) * np.exp(-t * 6.9 / sec), lo=250, hi=7000)
    ir[:int(0.02 * SR)] = 0
    m = len(x) + n
    return (np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)] / np.sqrt((ir ** 2).sum())).astype(np.float32)


duck = np.ones(N, np.float32)
for b4 in range(MACH * 4, ENDB * 4):
    b = b4 / 4
    if b % 4 not in (0, 2.75): continue
    i = int(bt(b) * SR); n = int(BEAT * SR)
    seg = 1 - 0.45 * np.exp(-np.arange(min(n, N - i)) / (0.07 * SR))
    duck[i:i + len(seg)] = np.minimum(duck[i:i + len(seg)], seg)
drums = np.stack([np.tanh(c * 1.2) for c in DRUM])
mix = DRY * (0.5 + 0.5 * duck) + BASS * duck + drums + np.stack([reverb(REV[0], seed=1), reverb(REV[1], seed=2)]) * 0.27
mix = np.stack([filt(c, lo=28, hi=16000) for c in mix])
mix /= np.abs(mix).max() + 1e-9
mix = np.tanh(mix * 2.0) / np.tanh(2.0)
fade = np.ones(N, np.float32); nf = int(0.7 * SR); fade[-nf:] = np.linspace(1, 0, nf) ** 2
fade[:int(0.01 * SR)] = np.linspace(0, 1, int(0.01 * SR))
mix = mix * fade / np.abs(mix).max() * 0.89
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype(np.int16).tobytes())
print("wrote", sys.argv[1], f"{DUR:.3f}s")
