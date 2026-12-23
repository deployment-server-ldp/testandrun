#!/usr/bin/env python3
"""Original score for Orchid spot #16 "Suction": 120 BPM, F minor, afro-house.
Four-on-the-floor kick, log-drum bass (pitched, sliding), congas and bongos in a 3-2 pattern,
shakers, open hats on the off-beat, warm Rhodes-style chords, an airy pad, and a short flute-like
lead motif. The intro teaser (fast cuts) is percussion + log drum; the full groove arrives
with the CAD section. Each section change gets a deep "inhale" boom (sub swell that lands, not a
riser) + a hand-drum flam; the logo gets a final hit and a held chord. No whooshes or risers.
usage: score.py OUT.wav"""
import sys, wave
import numpy as np

SR = 48000
BEAT = 60 / 120
CUT_BEATS = [0, 2, 4, 6, 8, 10, 12, 14, 16, 24, 30, 36, 44, 50, 54, 60, 66, 72, 78, 84, 92, 100, 106, 112,
             118, 124, 130, 134, 140, 144, 148]
SEC_BEATS = [16, 36, 60, 92, 140]   # CAD, indicator setup, machining, finishing passes, finished part
ENDB = 152
END = ENDB * BEAT
DUR = 164 * BEAT
N = int(SR * DUR)
rng = np.random.default_rng(120)
DRY = np.zeros((2, N), np.float32); DRUM = np.zeros((2, N), np.float32); REV = np.zeros((2, N), np.float32)
BASS = np.zeros((2, N), np.float32)


def hz(m): return 440.0 * 2 ** ((m - 69) / 12)
def tt(n): return np.arange(n, dtype=np.float32) / SR
def bt(b): return b * BEAT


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


# ------------------------------------------------------------- percussion
def kick(t0, g=0.85):
    n = int(0.3 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(50 + 110 * np.exp(-t * 35)) / SR) * np.exp(-t * 9)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=2000, hi=7000) * np.exp(-t * 280) * 0.2
    add(np.tanh(s * 1.7), t0, g, 0, 0.0, bus="drum")


def conga(t0, m=62, g=0.12, pan=0.3, slap=False):
    n = int(0.35 * SR); t = tt(n); f = hz(m)
    s = np.sin(2 * np.pi * np.cumsum(f * (1 + 0.25 * np.exp(-t * 60))) / SR) * np.exp(-t * (14 if not slap else 30))
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=800, hi=5000) * np.exp(-t * (80 if not slap else 45)) * (0.25 if not slap else 0.6)
    add(np.tanh(s * 1.3).astype(np.float32), t0, g, pan, 0.25, bus="drum")


def shaker(t0, g=0.022, pan=-0.3):
    n = int(0.08 * SR); t = tt(n)
    s = filt(rng.normal(0, 1, n).astype(np.float32), lo=5000, hi=12000) * np.minimum(1, t / 0.015) * np.exp(-t * 50)
    add(s, t0, g, pan, 0.05, bus="drum")


def ohat(t0, g=0.045):
    n = int(0.17 * SR); t = tt(n)
    add(filt(rng.normal(0, 1, n).astype(np.float32), lo=7000, hi=15000) * np.exp(-t * 24), t0, g, 0.2, 0.06, bus="drum")


def clap(t0, g=0.22):
    n = int(0.3 * SR); t = tt(n); s = np.zeros(n, np.float32)
    nz = filt(rng.normal(0, 1, n).astype(np.float32), lo=1100, hi=7000)
    for k, d in enumerate((0, 0.008, 0.016, 0.024)):
        i = int(d * SR); s[i:] += nz[:n - i] * np.exp(-t[:n - i] * (80 if k < 3 else 16))
    add(s * 0.6, t0, g, -0.05, 0.4, bus="drum")


def inhale_boom(t0, g=1.0):
    """a sub that swells for half a beat *before* the hit and lands on it (felt, not a riser)."""
    pre = int(0.25 * SR); n = int(2.0 * SR)
    tp = tt(pre)
    sw = np.sin(2 * np.pi * 34 * tp) * (tp / tp[-1]) ** 3 * 0.5
    add(sw.astype(np.float32), t0 - 0.25, g, 0, 0.0, bus="drum")
    t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(32 + 60 * np.exp(-t * 7)) / SR) * np.exp(-t * 1.7)
    add(np.tanh(s * 1.6).astype(np.float32), t0, 0.75 * g, 0, 0.1, bus="drum")
    for k, d in enumerate((0, 0.03, 0.055)):
        conga(t0 + d, 55 - k * 2, 0.2 * g, (-0.3, 0.3, 0)[k], slap=(k == 2))


# ------------------------------------------------------------- tonal
def logdrum(t0, m, g=0.3, dur=0.5, slide=0):
    n = int(dur * SR); t = tt(n)
    f = hz(m) * (1 + 0.5 * np.exp(-t * 40)) * 2 ** (slide * np.minimum(1, t / dur) / 12)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.3 * np.sin(4 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 12)
    s *= np.exp(-t * 5) * np.minimum(1, t / 0.003) * np.minimum(1, (dur - t) / 0.02)
    add(np.tanh(s * 1.8).astype(np.float32), t0, g, 0, 0.02, bus="bass")


def keys(t0, notes, dur, g=0.06, pan=0.0):
    n = int(dur * SR); t = tt(n); s = np.zeros(n, np.float32)
    for m in notes:
        f = hz(m)
        s += np.sin(2 * np.pi * f * t + 0.8 * np.exp(-t * 5) * np.sin(2 * np.pi * f * t)) * np.exp(-t * 1.8)
    s *= np.minimum(1, t / 0.004) * np.minimum(1, (dur - t) / 0.06)
    add(s / len(notes), t0, g, pan - 0.25, 0.45); add(np.roll(s, 400) / len(notes), t0, g, pan + 0.25, 0.45)


def pad(t0, notes, dur, g=0.04, att=0.8):
    n = int(dur * SR); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-9, 0, 9): s += saw(hz(m), n, 18, d)
    t = tt(n)
    s = filt(s, lo=180, hi=2000) / (3 * len(notes))
    s *= np.minimum(1, t / att) * np.minimum(1, (dur - t) / 0.6)
    add(s, t0, g, -0.4, 0.7); add(np.roll(s, 800), t0, g, 0.4, 0.7)


def flute(t0, m, dur, g=0.05, pan=0.15):
    n = int(dur * SR); t = tt(n); f = hz(m)
    vib = 1 + 0.006 * np.sin(2 * np.pi * 5.5 * t) * np.minimum(1, t / 0.3)
    ph = 2 * np.pi * np.cumsum(f * vib) / SR
    s = np.sin(ph) + 0.25 * np.sin(2 * ph) + 0.08 * np.sin(3 * ph)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=1500, hi=6000) * 0.06
    s *= np.minimum(1, t / 0.05) * np.minimum(1, (dur - t) / 0.08)
    add(s.astype(np.float32), t0, g, pan, 0.55)


def bell(t0, m, g=0.05, pan=0.0):
    n = int(2.4 * SR); t = tt(n); f = hz(m)
    s = sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-t * d) for r, a, d in ((1, 1, 1.5), (2.76, 0.35, 3.2), (5.4, 0.15, 6)))
    add((s * np.minimum(1, t / 0.002)).astype(np.float32), t0, g, pan, 0.6)


# ------------------------------------------------------------- arrangement: Fm9 - Db - Ab - Eb, one bar each
PROG = [(41, [60, 63, 65, 68, 72]), (37, [60, 65, 68, 72]), (44, [60, 63, 68, 72]), (39, [58, 63, 67, 70])]
CAD, SETUP, MACH, FINI, HAND = SEC_BEATS


def chord_at(b): return PROG[int(b // 4) % 4]


for b0 in range(0, ENDB, 4):
    root, ch = chord_at(b0)
    sec_gain = 1.0 if b0 < MACH else 1.12
    pad(bt(b0), [m - 12 for m in ch[:4]], bt(4) + 0.4, (0.05 if b0 >= CAD else 0.035) * sec_gain)
    # log drum: syncopated afro pattern, slides on the last hit of each 2-bar phrase
    pat = [(0, 0), (0.75, 0), (1.5, 12), (2.5, 0), (3.25, 7)]
    for off, iv in pat:
        sl = -2 if (off == 3.25 and (b0 // 4) % 2 == 1) else 0
        logdrum(bt(b0 + off), root - 12 + 24 + iv - 12, 0.3 if b0 >= CAD else 0.22, 0.45, sl)
    if b0 >= CAD:
        for off, du in ((0, 0.45), (1.5, 0.35), (3, 0.4)):
            keys(bt(b0 + off), ch[:4], du * BEAT + 0.3, 0.07 if b0 < HAND else 0.06)

# flute motif: answers every other bar from the setup section
motif = [(0, 77), (0.5, 75), (1, 72), (2, 75), (2.75, 77), (3.5, 80)]
for b0 in range(SETUP, ENDB, 8):
    root, ch = chord_at(b0)
    for off, m in motif:
        flute(bt(b0 + 4 + off), m, 0.45 if off < 3.5 else 0.9, 0.05 if b0 < HAND else 0.055)

# drums
for b4 in range(0, ENDB * 4):
    b = b4 / 4
    if b >= ENDB - 1: break
    rel = b % 4; pos = b4 % 4
    # percussion runs from the start (the fast teaser), kick from the CAD section
    shaker(bt(b), 0.022 if pos in (0, 2) else 0.013, (-0.3, 0.3)[pos % 2])
    # 3-2 conga pattern over two bars
    bar2 = (b // 4) % 2
    cpat = ((0, 0.75, 1.5), (2, 3)) if bar2 == 0 else ((0.5, 2), (2.75, 3.5))
    if rel in cpat[0]: conga(bt(b), 64, 0.11, 0.35)
    if rel in cpat[1]: conga(bt(b), 59, 0.12, -0.3, slap=(rel == 3))
    if b < CAD: continue
    if pos == 0: kick(bt(b), 0.85)
    if pos == 2: ohat(bt(b), 0.04 if b < MACH else 0.05)
    if pos == 0 and rel in (1, 3) and b >= SETUP: clap(bt(b), 0.2)
# last beat into the logo: conga roll, no riser
for k in range(8):
    conga(bt(ENDB - 1 + k / 8), 64 - (k % 2) * 5, 0.09 + 0.012 * k, (-0.3, 0.3)[k % 2])

# section hits + a light conga slap on other cuts after the teaser
for i, cb in enumerate(CUT_BEATS):
    if cb in SEC_BEATS:
        inhale_boom(bt(cb), 1.0)
    elif cb > CAD and i % 2 == 0:
        conga(bt(cb), 67, 0.1, 0.4, slap=True)

# logo
inhale_boom(END, 1.2)
pad(END, [41, 53, 60, 63, 67, 72], DUR - END, 0.09, 0.3)
logdrum(END, 29 + 12, 0.32, 1.2)
keys(END + 0.5, [65, 68, 72, 75, 79], 3.0, 0.08)
for k, m in enumerate([72, 75, 77, 80, 84]):
    flute(END + 0.9 + k * 0.16, m, 0.3 if k < 4 else 1.4, 0.045)
bell(END + 1.25, 84, 0.05); bell(END + 2.4, 89, 0.035, 0.3)


# ------------------------------------------------------------- mix
def reverb(x, sec=2.4, seed=0):
    r = np.random.default_rng(seed); n = int(sec * SR); t = tt(n)
    ir = filt(r.normal(0, 1, n).astype(np.float32) * np.exp(-t * 6.9 / sec), lo=250, hi=7000)
    ir[:int(0.02 * SR)] = 0
    m = len(x) + n
    return (np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)] / np.sqrt((ir ** 2).sum())).astype(np.float32)


duck = np.ones(N, np.float32)
for beat in range(CAD, ENDB - 1):
    i = int(bt(beat) * SR); n = int(BEAT * SR)
    seg = 1 - 0.4 * np.exp(-np.arange(min(n, N - i)) / (0.07 * SR))
    duck[i:i + len(seg)] = np.minimum(duck[i:i + len(seg)], seg)
drums = np.stack([np.tanh(c * 1.2) for c in DRUM])
mix = DRY * (0.5 + 0.5 * duck) + BASS * (0.6 + 0.4 * duck) + drums + np.stack([reverb(REV[0], seed=1), reverb(REV[1], seed=2)]) * 0.26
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
