#!/usr/bin/env python3
"""Original score for Orchid spot #3 "Graphite & Gold": 96 BPM, E minor, hybrid-orchestral.
Felt piano motif, spiccato string ostinato, taiko and timpani, sub hits. No whooshes: every
picture cut lands on a musical accent (piano/pizz note or drum) instead.
usage: score.py OUT.wav"""
import sys, wave
import numpy as np

SR = 48000
BEAT = 60 / 96
BAR = 4 * BEAT
CUTS = [0, 2.5, 3.75, 5.625, 6.875, 8.125, 8.75, 9.375, 10.625, 11.25, 13.125]
HIT1, HIT2, FIN, END = 5.625, 9.375, 13.125, 15.0
DUR = END + 7 * BEAT
N = int(SR * DUR)
rng = np.random.default_rng(21)
BUS = {k: np.zeros((2, N), np.float32) for k in ("dry", "duck", "rev")}
SC = np.ones(N, np.float32)


def hz(m): return 440.0 * 2 ** ((m - 69) / 12)
def tt(n): return np.arange(n, dtype=np.float32) / SR


def add(sig, t0, g=1.0, pan=0.0, rev=0.2, duck=False):
    i = int(t0 * SR)
    if i >= N or i < 0: return
    sig = sig[:N - i] * g
    lr = (np.sqrt(0.5 * (1 - pan)), np.sqrt(0.5 * (1 + pan)))
    b = BUS["duck" if duck else "dry"]
    for c in range(2):
        b[c, i:i + len(sig)] += sig * lr[c]
        BUS["rev"][c, i:i + len(sig)] += sig * lr[c] * rev


def filt(x, lo=None, hi=None):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR); m = np.ones_like(f)
    if hi: m /= np.sqrt(1 + (f / hi) ** 4)
    if lo: m /= np.sqrt(1 + (lo / np.maximum(f, 1e-3)) ** 4)
    return np.fft.irfft(X * m, len(x)).astype(np.float32)


def saw(f, n, harm=24, det=0.0):
    t = tt(n); f = f * 2 ** (det / 1200); o = np.zeros(n, np.float32); ph = rng.uniform(0, 6)
    for h in range(1, harm + 1):
        if f * h > 16000: break
        o += np.sin(2 * np.pi * f * h * t + ph * h) / h
    return o * 0.6


# ------------------------------------------------------------- instruments
def piano(t0, m, g=0.4, dur=3.0, pan=0.0):
    n = int(dur * SR); t = tt(n); f = hz(m); s = np.zeros(n, np.float32)
    for k in range(1, 9):
        fk = f * k * np.sqrt(1 + 0.0004 * k * k)
        s += np.sin(2 * np.pi * fk * t) * (0.9 ** k / k ** 0.6) * np.exp(-t * (1.3 + 0.9 * k))
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=1500, hi=6000) * np.exp(-t * 120) * 0.05  # felt hammer
    s *= np.minimum(1, t * 600)
    add(filt(s, hi=4500), t0, g, pan, 0.5, duck=True)


def spicc(t0, m, g=0.2, pan=0.0):
    n = int(0.22 * SR); t = tt(n)
    s = saw(hz(m), n, 20, -6) + saw(hz(m), n, 20, 7)
    e = np.minimum(1, t / 0.006) * np.exp(-t * 16)
    add(filt(s * e, lo=70, hi=2600), t0, g, pan, 0.3, duck=True)


def pad(t0, notes, dur, g=0.3):
    n = int(dur * SR); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-6, 6): s += saw(hz(m), n, 14, d)
    t = tt(n); e = np.minimum(1, t / 0.6) * np.minimum(1, (dur - t) / 0.4)
    s = filt(s, lo=80, hi=1200) / (2 * len(notes)) * e
    add(s, t0, g, -0.3, 0.6, duck=True); add(np.roll(s, 700), t0, g, 0.3, 0.6, duck=True)


def taiko(t0, g=1.0, pitch=58, duck=True):
    n = int(1.3 * SR); t = tt(n)
    f = pitch * (1 + 0.7 * np.exp(-t * 28))
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 3.6)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=120, hi=1500) * np.exp(-t * 26) * 0.55
    add(np.tanh(s * 1.4), t0, g, rng.uniform(-0.15, 0.15), 0.35)
    if duck:
        i = int(t0 * SR); env = 1 - 0.5 * np.exp(-tt(int(0.4 * SR)) * 9)
        SC[i:i + len(env)] = np.minimum(SC[i:i + len(env)], env[:N - i])


def rim(t0, g=0.15):
    n = int(0.08 * SR); t = tt(n)
    s = (np.sin(2 * np.pi * 1700 * t) * 0.6 + filt(rng.normal(0, 1, n).astype(np.float32), lo=2500)) * np.exp(-t * 90)
    add(s, t0, g, rng.uniform(-0.4, 0.4), 0.25)


def timpani(t0, m=40, g=0.5, dur=1.4):
    n = int(dur * SR); t = tt(n); f = hz(m)
    s = (np.sin(2 * np.pi * f * t) + 0.5 * np.sin(2 * np.pi * f * 1.5 * t) + 0.3 * np.sin(2 * np.pi * f * 1.98 * t)) * np.exp(-t * 2.5)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=60, hi=600) * np.exp(-t * 40) * 0.4
    add(s.astype(np.float32), t0, g, 0, 0.4)


def sub_hit(t0, g=1.0):
    n = int(3.5 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(34 + 60 * np.exp(-t * 9)) / SR) * np.exp(-t * 1.2)
    add(np.tanh(s * 1.5).astype(np.float32), t0, g, 0, 0.15)


def celesta(t0, m, g=0.2, pan=0.0):
    n = int(1.6 * SR); t = tt(n); f = hz(m)
    s = (np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * f * 4 * t) * np.exp(-t * 6)) * np.exp(-t * 3)
    add((s * np.minimum(1, t * 800)).astype(np.float32), t0, g, pan, 0.7)


# ------------------------------------------------------------- arrangement
# bar chords: Em C G D | Em C(->B) | Em(add9)
BARS = [([52, 55, 59], 40), ([48, 52, 55], 36), ([55, 59, 62], 43), ([50, 54, 57], 38),
        ([52, 55, 59], 40), ([48, 52, 55], 36), ([52, 55, 59, 66], 40)]
MOTIF = [64, 67, 71, 74, 71, 67]  # E G B D B G (piano, 8ths with rests)
for b, (ch, root) in enumerate(BARS):
    t0 = b * BAR
    if t0 >= DUR: break
    d = min(BAR, DUR - t0)
    if t0 >= END:
        d = DUR - t0
    pad(t0, ch, d + 0.05, 0.28 if t0 < HIT1 else 0.36)
    # bass note (low strings) under each bar
    n = int(d * SR); tb = tt(n)
    bs = (saw(hz(root - 12), n, 10) * np.minimum(1, tb / 0.3) * np.minimum(1, (d - tb) / 0.2))
    add(filt(bs, hi=500), t0, 0.0 if t0 < 2.5 else 0.35, 0, 0.2, duck=True)
    if t0 == 12.5:  # C -> B tension in the second half of the bar
        pad(t0 + 2 * BEAT, [47, 51, 54], 2 * BEAT, 0.3)

# piano motif: sparse in the opening, answering phrases later
for k in range(8):
    piano(k * BEAT / 2 * 1.0 + 0.0, MOTIF[k % 6], 0.32 if k % 2 == 0 else 0.22, 3.0, 0.3 * np.sin(k))
for k, m in enumerate([71, 69, 67, 64]):
    piano(2.5 + k * BEAT, m, 0.25, 2.5, -0.2)
for k, m in enumerate([76, 74, 71, 74, 79, 78]):
    piano(HIT2 + k * BEAT / 2, m, 0.18, 2.0, 0.25)

# spiccato ostinato from 2.5 (8ths), 16ths after HIT1, octave doubled after HIT2
def root_at(t):
    return BARS[min(int(t // BAR), len(BARS) - 1)][1]


OST = [0, 12, 7, 12, 3, 12, 7, 12]
t = 2.5
while t < END - 2 * BEAT:
    step = BEAT / 2 if t < HIT1 else BEAT / 4
    k = int(round((t - 2.5) / step))
    m = root_at(t) + 12 + OST[k % 8]
    if t >= 12.5 + 2 * BEAT and t < END: m = 47 + 12 + OST[k % 8]
    spicc(t, m, 0.16 if t < HIT1 else 0.13, -0.3)
    if t >= HIT2: spicc(t, m + 12, 0.07, 0.35)
    t += step

# drums
b = 0
while True:
    tb = HIT1 + b * BEAT
    if tb >= END - 2 * BEAT: break
    half = tb >= FIN
    if b % 4 == 0 or (not half and b % 4 == 2):
        taiko(tb, 0.85 if b % 4 == 0 else 0.6)
    if not half and b % 8 == 7:
        taiko(tb + BEAT / 2, 0.45, 75)
    if not half:
        rim(tb + BEAT / 2, 0.12)
        if tb >= HIT2: rim(tb + BEAT / 4 * 3, 0.07)
    b += 1
# timpani build into the logo (tonal roll, no noise riser)
for k in range(16):
    timpani(END - 2 * BEAT + k * BEAT / 8, 40, 0.12 + 0.3 * k / 16, 0.5)

# every picture cut sits on a musical accent
for c in CUTS[1:]:
    if c in (HIT1, HIT2): continue
    m = root_at(c) + 24
    spicc(c, m, 0.18, 0.1)
    celesta(c, m + 12, 0.07, -0.2)

# story hits
for h in (HIT1, HIT2):
    sub_hit(h, 0.75); taiko(h, 1.0, 50); timpani(h, 40, 0.5, 2.0)
sub_hit(FIN, 0.45); timpani(FIN, 40, 0.35)

# logo card: big hit, then the milling-pass reveal rides a rising celesta run
sub_hit(END, 1.0); taiko(END, 1.0, 46); timpani(END, 40, 0.6, 3.0)
for m, p in ((40, 0), (52, -0.3), (59, 0.3), (64, -0.1), (66, 0.2)):
    piano(END, m, 0.3, 4.3, p)
run = [64, 66, 67, 71, 74, 76, 78, 79, 83, 86]
for k, m in enumerate(run):
    celesta(END + 0.75 + k * 1.25 / len(run), m, 0.09 + 0.05 * k / len(run), -0.5 + k / len(run))
celesta(END + 2.05, 88, 0.16)
piano(END + 2.05, 76, 0.18, 2.3, 0.2)
pad(END, [40, 47, 52, 55, 59, 66], DUR - END, 0.38)


# ------------------------------------------------------------- mix
def reverb(x, sec=3.0, seed=0):
    r = np.random.default_rng(seed); n = int(sec * SR); t = tt(n)
    ir = filt(r.normal(0, 1, n).astype(np.float32) * np.exp(-t * 6.9 / sec), lo=200, hi=6000)
    ir[:int(0.02 * SR)] = 0
    m = len(x) + n
    return (np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)] / np.sqrt((ir ** 2).sum())).astype(np.float32)


mix = BUS["dry"] + BUS["duck"] * SC + np.stack([reverb(BUS["rev"][0], seed=1), reverb(BUS["rev"][1], seed=2)]) * 0.32
mix = np.stack([filt(c, lo=28) for c in mix])
mix /= np.abs(mix).max() + 1e-9
mix = np.tanh(mix * 1.4) / np.tanh(1.4)
fade = np.ones(N, np.float32); nf = int(0.6 * SR); fade[-nf:] = np.linspace(1, 0, nf) ** 2
fade[:int(0.02 * SR)] = np.linspace(0, 1, int(0.02 * SR))
mix = mix * fade
mix = mix / np.abs(mix).max() * 0.89
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype(np.int16).tobytes())
print("wrote", sys.argv[1], f"{DUR:.3f}s")
