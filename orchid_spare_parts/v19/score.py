#!/usr/bin/env python3
"""Original score for Orchid spot #18 "Mesh": 116 BPM nu-disco / electro-funk, E minor.
Four-on-the-floor kick, off-beat open hats, claps on 2 and 4, an octave disco bass in eighths,
a muted funk guitar in sixteenths, Rhodes chords, string stabs and a short synth-brass lead.
The film's first cut lands two beats in, so the score opens with a two-beat pickup (bass run
and tom fill) and the bars run from beat 2. Each section change gets an orchestra-style stab
(brass + strings + low boom) on the downbeat with a tom fill before it; the logo gets a final
stab and a held chord with a harp-like arpeggio. No whooshes or risers.
usage: score.py OUT.wav"""
import sys, wave
import numpy as np

SR = 48000
BEAT = 60 / 116
OFF = 2                          # bars start on video beat 2
CUT_BEATS = [0, 6, 8, 10, 12, 18, 20, 24, 26, 30, 36, 42, 46, 50]
SEC_BEATS = [6, 26, 46]          # CAD, spindle close-up, finished part in hand
ENDB = 58
END = ENDB * BEAT
DUR = 70 * BEAT
N = int(SR * DUR)
rng = np.random.default_rng(116)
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


# ------------------------------------------------------------- drums
def kick(t0, g=0.8):
    n = int(0.32 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(52 + 120 * np.exp(-t * 32)) / SR) * np.exp(-t * 8)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=1800, hi=7000) * np.exp(-t * 250) * 0.25
    add(np.tanh(s * 1.6), t0, g, 0, 0.0, bus="drum")


def clap(t0, g=0.25):
    n = int(0.32 * SR); t = tt(n); s = np.zeros(n, np.float32)
    nz = filt(rng.normal(0, 1, n).astype(np.float32), lo=1000, hi=7500)
    for k, d in enumerate((0, 0.009, 0.018, 0.027)):
        i = int(d * SR); s[i:] += nz[:n - i] * np.exp(-t[:n - i] * (85 if k < 3 else 15))
    add(s * 0.6, t0, g, -0.05, 0.35, bus="drum")


def hat(t0, g=0.03, pan=0.25, open_=False):
    n = int((0.22 if open_ else 0.05) * SR); t = tt(n)
    s = filt(rng.normal(0, 1, n).astype(np.float32), lo=7000, hi=15000) * np.exp(-t * (16 if open_ else 100))
    add(s, t0, g, pan, 0.05, bus="drum")


def tom(t0, m, g=0.22, pan=0.0):
    n = int(0.5 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(hz(m) * (1 + 0.4 * np.exp(-t * 25))) / SR) * np.exp(-t * 8)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=300, hi=3000) * np.exp(-t * 40) * 0.3
    add(np.tanh(s * 1.3).astype(np.float32), t0, g, pan, 0.3, bus="drum")


def boom(t0, g=0.8):
    n = int(1.8 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(36 + 70 * np.exp(-t * 8)) / SR) * np.exp(-t * 2.0)
    add(np.tanh(s * 1.6).astype(np.float32), t0, g, 0, 0.15, bus="drum")


# ------------------------------------------------------------- tonal
def dbass(t0, m, dur, g=0.3):
    n = int(dur * SR); t = tt(n)
    s = saw(hz(m), n, 14) + 0.6 * np.sin(2 * np.pi * hz(m) * t)
    cut = 300 + 1500 * np.exp(-t * 18)
    s = filt(s, hi=900) * np.exp(-t * 3) * np.minimum(1, t / 0.003) * np.minimum(1, (dur - t) / 0.02)
    s = s * (0.6 + 0.4 * cut / cut.max())
    add(np.tanh(s * 2.0).astype(np.float32), t0, g, 0, 0.02, bus="bass")


def guitar(t0, notes, g=0.03, pan=0.35, mute=True):
    n = int((0.07 if mute else 0.22) * SR); t = tt(n); s = np.zeros(n, np.float32)
    for k, m in enumerate(notes):
        d = int(k * 0.004 * SR)
        f = hz(m); ss = saw(f, n - d, 20) * np.exp(-tt(n - d) * (60 if mute else 9))
        s[d:] += ss
    s = filt(s, lo=500, hi=4500, bp=[(1800, 900, 1.0)])
    add(s / len(notes), t0, g, pan, 0.15)


def rhodes(t0, notes, dur, g=0.06):
    n = int(dur * SR); t = tt(n); s = np.zeros(n, np.float32)
    for m in notes:
        f = hz(m)
        s += np.sin(2 * np.pi * f * t + 0.9 * np.exp(-t * 4) * np.sin(2 * np.pi * f * t)) * np.exp(-t * 1.5)
    s *= np.minimum(1, t / 0.004) * np.minimum(1, (dur - t) / 0.05)
    trem = 1 + 0.15 * np.sin(2 * np.pi * 4.5 * t)
    add(s * trem / len(notes), t0, g, -0.3, 0.4); add(s * (2 - trem) / len(notes), t0, g, 0.3, 0.4)


def strings(t0, notes, dur, g=0.05, att=0.03):
    n = int(dur * SR); s = np.zeros(n, np.float32); t = tt(n)
    for m in notes:
        for d in (-8, 0, 8): s += saw(hz(m), n, 22, d)
    s = filt(s, lo=200, hi=5000) / (3 * len(notes))
    s *= np.minimum(1, t / att) * np.minimum(1, (dur - t) / 0.12)
    add(s, t0, g, -0.35, 0.55); add(np.roll(s, 700), t0, g, 0.35, 0.55)


def brass(t0, notes, dur, g=0.07):
    n = int(dur * SR); t = tt(n); s = np.zeros(n, np.float32)
    for m in notes: s += saw(hz(m), n, 30, rng.uniform(-5, 5))
    s = filt(s / len(notes), hi=3200) * np.minimum(1, t / 0.015) * np.minimum(1, (dur - t) / 0.08)
    s = np.tanh(s * 2.2) * (0.55 + 0.45 * np.exp(-t * 5))
    add(s.astype(np.float32), t0, g, 0.05, 0.45)


def harp(t0, m, g=0.04, pan=0.0):
    n = int(1.6 * SR); t = tt(n); f = hz(m)
    s = (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t) * np.exp(-t * 4)) * np.exp(-t * 2.5)
    add((s * np.minimum(1, t / 0.002)).astype(np.float32), t0, g, pan, 0.6)


# ------------------------------------------------------------- arrangement: Em9 - A13 - Cmaj7 - B7sus/B7, one bar each
PROG = [(40, [62, 66, 67, 71]), (45, [61, 66, 67, 71]), (36, [59, 64, 67, 71]), (35, [59, 63, 66, 69])]
S1, S2, S3 = SEC_BEATS


def chord_at(b): return PROG[int((b - OFF) // 4) % 4]


# pickup: bass run up to E, a short tom fill and an open hat into the first bar
for k, (off, m) in enumerate([(0, 28), (0.5, 31), (1.0, 33), (1.5, 35)]):
    dbass(bt(off), m + 12, BEAT * 0.45, 0.28)
for k, off in enumerate((1.0, 1.25, 1.5, 1.75)):
    tom(bt(off), (52, 48, 45, 43)[k], 0.16 + 0.02 * k, (0.3, 0.1, -0.1, -0.3)[k])
kick(bt(0), 0.7); hat(bt(1.5), 0.04, open_=True)
rhodes(bt(0), [62, 66, 67, 71], bt(2), 0.05)

for b0 in range(OFF, ENDB, 4):
    root, ch = chord_at(b0)
    lift = 1.0 if b0 < S2 else 1.12
    # octave disco bass
    for k in range(8):
        m = root + (12 if k % 2 else 0)
        if k == 7 and root == 35: m = root + 10
        dbass(bt(b0 + k / 2), m, BEAT * 0.42, 0.3 * lift)
    # Rhodes on the "and" of 1 and on 3, held
    rhodes(bt(b0 + 0.5), ch, bt(1.4), 0.06)
    rhodes(bt(b0 + 2.5), ch, bt(1.4), 0.055)
    # muted guitar in sixteenths, accents on the off-beats
    for k in range(16):
        acc = k % 4 == 2
        guitar(bt(b0 + k / 4), [c + 12 for c in ch[1:]], 0.035 if acc else 0.02, 0.35, mute=not acc)
    if b0 >= S2:   # string stabs answer the bar
        strings(bt(b0 + 1.5), [c + 12 for c in ch], bt(0.4), 0.045 * lift)
        strings(bt(b0 + 3.5), [c + 12 for c in ch[:3]], bt(0.35), 0.04 * lift)

# synth-brass lead from the last section
lead = [(0, 79), (0.5, 78), (1, 76), (1.75, 74), (2.5, 76), (3, 71)]
for b0 in range(S3, ENDB - 2, 8):
    for off, m in lead:
        brass(bt(b0 + 4 + off), [m], bt(0.4), 0.045)

# drums
for b8 in range(OFF * 4, ENDB * 4):
    b = b8 / 4
    rel = (b - OFF) % 4; pos = b8 % 4
    if pos == 0: kick(bt(b), 0.8)
    if pos == 2: hat(bt(b), 0.042 if b >= S2 else 0.035, 0.2, open_=True)
    if pos in (1, 3): hat(bt(b), 0.016, -0.25)
    if pos == 0 and rel in (1, 3): clap(bt(b), 0.24)

# section hits, each with a tom fill on the last beat before it
for sb in SEC_BEATS + [ENDB]:
    if sb > 2:
        for k, off in enumerate((-1.0, -0.75, -0.5, -0.25)):
            tom(bt(sb + off), (52, 48, 45, 41)[k], 0.17 + 0.02 * k, (0.3, 0.1, -0.1, -0.3)[k])
for sb in SEC_BEATS:
    root, ch = chord_at(sb)
    boom(bt(sb), 0.75)
    brass(bt(sb), [root + 24, root + 31, root + 36], bt(0.6), 0.09)
    strings(bt(sb), [c + 12 for c in ch], bt(0.6), 0.06)
    hat(bt(sb), 0.05, 0, open_=True)
# a light open-hat accent on other cuts
for cb in CUT_BEATS:
    if cb not in SEC_BEATS and cb > OFF: hat(bt(cb) + 0.005, 0.03, -0.3, open_=True)

# logo
boom(END, 0.95); kick(END, 0.8)
brass(END, [40 + 12, 47 + 12, 52 + 12, 55 + 12], bt(1.2), 0.1)
strings(END, [52, 59, 62, 66, 67, 71], DUR - END, 0.06, att=0.05)
rhodes(END, [52, 62, 66, 67, 71], DUR - END - 0.2, 0.07)
dbass(END, 28, bt(3), 0.3)
for k, m in enumerate([64, 67, 71, 74, 78, 79, 83]):
    harp(END + 0.75 + k * 0.11, m, 0.04, (-0.3, 0.3)[k % 2])


# ------------------------------------------------------------- mix
def reverb(x, sec=2.2, seed=0):
    r = np.random.default_rng(seed); n = int(sec * SR); t = tt(n)
    ir = filt(r.normal(0, 1, n).astype(np.float32) * np.exp(-t * 6.9 / sec), lo=250, hi=7000)
    ir[:int(0.02 * SR)] = 0
    m = len(x) + n
    return (np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)] / np.sqrt((ir ** 2).sum())).astype(np.float32)


duck = np.ones(N, np.float32)
for beat in range(OFF, ENDB):
    i = int(bt(beat) * SR); n = int(BEAT * SR)
    seg = 1 - 0.35 * np.exp(-np.arange(min(n, N - i)) / (0.06 * SR))
    duck[i:i + len(seg)] = np.minimum(duck[i:i + len(seg)], seg)
drums = np.stack([np.tanh(c * 1.2) for c in DRUM])
mix = DRY * (0.55 + 0.45 * duck) + BASS * (0.65 + 0.35 * duck) + drums + np.stack([reverb(REV[0], seed=1), reverb(REV[1], seed=2)]) * 0.24
mix = np.stack([filt(c, lo=28, hi=16000) for c in mix])
mix /= np.abs(mix).max() + 1e-9
mix = np.tanh(mix * 2.0) / np.tanh(2.0)
fade = np.ones(N, np.float32); nf = int(0.8 * SR); fade[-nf:] = np.linspace(1, 0, nf) ** 2
fade[:int(0.01 * SR)] = np.linspace(0, 1, int(0.01 * SR))
mix = mix * fade / np.abs(mix).max() * 0.89
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype(np.int16).tobytes())
print("wrote", sys.argv[1], f"{DUR:.3f}s")
