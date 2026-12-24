#!/usr/bin/env python3
"""Original score for Orchid spot #17 "Louvre": 140 BPM half-time cinematic trap, D minor.
Staccato string ostinato in eighths, taiko pulse, gliding 808, half-time snare on beat 3,
trap hats with rolls, a low choir pad and a bright pluck motif. The first section (opening
milling shots) is ostinato + taikos + light hats; the 808 and snare arrive with the coolant
section. Each louvre turn lands on a downbeat with a taiko flam, a low brass stab and a metal
ring. The logo gets a final taiko hit and a held chord. No whooshes or risers.
usage: score.py OUT.wav"""
import sys, wave
import numpy as np

SR = 48000
BEAT = 60 / 140
CUT_BEATS = [0, 6, 12, 18, 24, 30, 36, 42]
SEC_BEATS = [12, 24, 36]   # coolant milling, CAD, finished part in hand
ENDB = 48
END = ENDB * BEAT
DUR = 60 * BEAT
N = int(SR * DUR)
rng = np.random.default_rng(140)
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
def taiko(t0, g=0.5, pan=0.0, m=38):
    n = int(1.2 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(hz(m) * (1 + 0.6 * np.exp(-t * 30))) / SR) * np.exp(-t * 4.5)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=150, hi=1500) * np.exp(-t * 22) * 0.5
    add(np.tanh(s * 1.5).astype(np.float32), t0, g, pan, 0.35, bus="drum")


def snare(t0, g=0.32):
    n = int(0.45 * SR); t = tt(n)
    s = np.sin(2 * np.pi * 190 * t) * np.exp(-t * 28) * 0.6
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=1400, hi=9000) * np.exp(-t * 13)
    add(np.tanh(s * 1.4).astype(np.float32), t0, g, 0.03, 0.4, bus="drum")


def hat(t0, g=0.03, pan=0.25, open_=False):
    n = int((0.2 if open_ else 0.05) * SR); t = tt(n)
    s = filt(rng.normal(0, 1, n).astype(np.float32), lo=7500, hi=15000) * np.exp(-t * (18 if open_ else 110))
    add(s, t0, g, pan, 0.04, bus="drum")


def metal(t0, g=0.06):
    n = int(2.5 * SR); t = tt(n)
    s = sum(a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * np.exp(-t * d)
            for f, a, d in ((523, 1, 1.6), (1217, 0.6, 2.2), (2011, 0.4, 3.0), (3307, 0.25, 4.5)))
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=3000, hi=9000) * np.exp(-t * 40) * 0.6
    add(s.astype(np.float32), t0, g, 0.2, 0.6)


# ------------------------------------------------------------- tonal
def b808(t0, m, dur, g=0.42, glide_from=None):
    n = int(dur * SR); t = tt(n)
    f = np.full(n, hz(m), np.float32)
    if glide_from is not None:
        f = hz(m) * 2 ** ((glide_from - m) * np.exp(-t / 0.06) / 12)
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = np.sin(ph) * np.minimum(1, t / 0.004) * np.minimum(1, (dur - t) / 0.04) * np.exp(-t * 0.9)
    s += np.sin(2 * np.pi * 55 * t) * np.exp(-t * 40) * 0.5                 # click/knock
    add(np.tanh(s * 2.2).astype(np.float32) * 0.8, t0, g, 0, 0.0, bus="bass")


def strings_stac(t0, m, g=0.05, pan=0.0):
    n = int(0.2 * SR); t = tt(n)
    s = saw(hz(m), n, 24, -6) + saw(hz(m), n, 24, 7)
    s = filt(s, lo=150, hi=4500) * np.minimum(1, t / 0.006) * np.exp(-t * 16)
    add(s.astype(np.float32), t0, g, pan, 0.35)


def choir(t0, notes, dur, g=0.04):
    n = int(dur * SR); s = np.zeros(n, np.float32); t = tt(n)
    for m in notes:
        for d in (-7, 0, 7): s += saw(hz(m), n, 16, d)
    s = filt(s, hi=1800, bp=[(500, 220, 1.0), (900, 300, 0.7), (2400, 500, 0.3)]) / (3 * len(notes))
    s *= np.minimum(1, t / 0.6) * np.minimum(1, (dur - t) / 0.5)
    add(s, t0, g, -0.35, 0.8); add(np.roll(s, 900), t0, g, 0.35, 0.8)


def brass(t0, notes, g=0.07, dur=1.2):
    n = int(dur * SR); t = tt(n); s = np.zeros(n, np.float32)
    for m in notes:
        s += saw(hz(m), n, 30, rng.uniform(-6, 6))
    cut = 400 + 2200 * np.exp(-t * 6)
    s = filt(s / len(notes), hi=2600) * (0.5 + 0.5 * np.exp(-t * 2)) * np.minimum(1, t / 0.02) * np.minimum(1, (dur - t) / 0.2)
    s = np.tanh(s * 2) * (cut / cut.max())
    add(s.astype(np.float32), t0, g, 0, 0.5)


def pluck(t0, m, g=0.05, pan=0.0):
    n = int(0.9 * SR); t = tt(n); f = hz(m)
    s = (np.sin(2 * np.pi * f * t + 1.4 * np.exp(-t * 9) * np.sin(2 * np.pi * 2 * f * t))) * np.exp(-t * 6)
    add((s * np.minimum(1, t / 0.002)).astype(np.float32), t0, g, pan, 0.5)


# ------------------------------------------------------------- arrangement: Dm - Bb - Gm - A, one bar each
PROG = [(38, [62, 65, 69]), (34, [62, 65, 70]), (31, [62, 67, 70]), (33, [61, 64, 69])]
S1, S2, S3 = SEC_BEATS


def chord_at(b): return PROG[int(b // 4) % 4]


for b0 in range(0, ENDB, 4):
    root, ch = chord_at(b0)
    # string ostinato: root-fifth-octave pattern in eighths
    pat = [0, 12, 7, 12, 0, 12, 7, 15] if root != 33 else [0, 12, 7, 12, 0, 12, 7, 16]
    for k, iv in enumerate(pat):
        acc = 1.25 if k in (0, 3, 6) else 1.0
        strings_stac(bt(b0 + k / 2), root + 12 + iv, 0.05 * acc * (1.0 if b0 < S1 else 1.1), (-0.3, 0.3)[k % 2])
    choir(bt(b0), [m - 12 for m in ch], bt(4) + 0.4, 0.03 if b0 < S1 else 0.045)
    if b0 >= S1:
        b808(bt(b0), root, bt(2.5), 0.42)
        if root == 33:
            b808(bt(b0 + 3), root + 5, bt(1), 0.36, glide_from=root)
        else:
            b808(bt(b0 + 2.75), root, bt(1.2), 0.34)

# pluck motif from the CAD section
mot = [(0, 74), (0.75, 77), (1.5, 81), (2, 79), (3, 77), (3.5, 76)]
for b0 in range(S2, ENDB, 8):
    for off, m in mot:
        pluck(bt(b0 + off), m, 0.055, 0.2)
        pluck(bt(b0 + 4 + off), m - (2 if off == 3.5 else 0), 0.045, -0.2)

# drums
for b16 in range(0, ENDB * 4):
    b = b16 / 4
    if b >= ENDB - 0.5: break
    rel = b % 4; pos = b16 % 4
    if b < S1:   # intro: taiko pulse + eighth hats
        if rel in (0, 2.5): taiko(bt(b), 0.42 if rel == 0 else 0.3, (-0.2, 0.2)[rel > 0])
        if pos in (0, 2): hat(bt(b), 0.022)
        continue
    if rel == 0 or rel == 2.5: taiko(bt(b), 0.35, 0, 36)
    if rel == 2: snare(bt(b), 0.32)
    # trap hats: eighths, sixteenths in the 2nd half of the bar, a triplet roll every other bar
    bar = int(b // 4)
    if rel < 2 and pos in (0, 2): hat(bt(b), 0.03)
    elif rel >= 2 and not (bar % 2 == 1 and rel >= 3): hat(bt(b), 0.026 if pos % 2 else 0.032)
    if bar % 2 == 1 and rel == 3 and pos == 0:
        for k in range(6): hat(bt(b + k / 6), 0.018 + 0.004 * k, (-0.3, 0.3)[k % 2])
    if rel == 1.5 and bar % 4 == 3: hat(bt(b), 0.03, open_=True)

# section hits (land on the downbeat of each louvre turn)
for sb in SEC_BEATS:
    taiko(bt(sb) - 0.03, 0.45, -0.3, 40); taiko(bt(sb), 0.7, 0.2, 35)
    root, ch = chord_at(sb)
    brass(bt(sb), [root, root + 7, root + 12], 0.08, 1.4)
    metal(bt(sb), 0.05)
# light taiko on the kick / rack cuts
for cb in CUT_BEATS:
    if cb not in SEC_BEATS and cb > 0: taiko(bt(cb), 0.32, 0.3, 43)

# logo
taiko(END - 0.03, 0.5, -0.3, 40); taiko(END, 0.85, 0.2, 33)
brass(END, [38, 45, 50, 53], 0.1, 3.0)
b808(END, 38, 3.0, 0.45)
choir(END, [50, 57, 62, 65], DUR - END, 0.07)
metal(END, 0.06)
for k, m in enumerate([74, 77, 81, 86]):
    pluck(END + 0.8 + k * 0.18, m, 0.05, (-0.2, 0.2)[k % 2])


# ------------------------------------------------------------- mix
def reverb(x, sec=2.6, seed=0):
    r = np.random.default_rng(seed); n = int(sec * SR); t = tt(n)
    ir = filt(r.normal(0, 1, n).astype(np.float32) * np.exp(-t * 6.9 / sec), lo=250, hi=7000)
    ir[:int(0.02 * SR)] = 0
    m = len(x) + n
    return (np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)] / np.sqrt((ir ** 2).sum())).astype(np.float32)


duck = np.ones(N, np.float32)
for b0 in range(S1, ENDB, 4):
    for off in (0, 2.5):
        i = int(bt(b0 + off) * SR); n = int(BEAT * SR)
        seg = 1 - 0.4 * np.exp(-np.arange(min(n, N - i)) / (0.09 * SR))
        duck[i:i + len(seg)] = np.minimum(duck[i:i + len(seg)], seg)
drums = np.stack([np.tanh(c * 1.2) for c in DRUM])
mix = DRY * (0.55 + 0.45 * duck) + BASS + drums + np.stack([reverb(REV[0], seed=1), reverb(REV[1], seed=2)]) * 0.25
mix = np.stack([filt(c, lo=28, hi=16000) for c in mix])
mix /= np.abs(mix).max() + 1e-9
mix = np.tanh(mix * 2.2) / np.tanh(2.2)
fade = np.ones(N, np.float32); nf = int(0.8 * SR); fade[-nf:] = np.linspace(1, 0, nf) ** 2
fade[:int(0.01 * SR)] = np.linspace(0, 1, int(0.01 * SR))
mix = mix * fade / np.abs(mix).max() * 0.89
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype(np.int16).tobytes())
print("wrote", sys.argv[1], f"{DUR:.3f}s")
