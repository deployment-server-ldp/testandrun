#!/usr/bin/env python3
"""Original score for Orchid spot #4 "Polar Tech": 124 BPM, F# minor, modern tech-minimal.
Marimba + glass plucks, airy formant pad, punchy four-on-the-floor, offbeat hats, plucked bass.
No whooshes or noise risers: every picture cut is met by a glass-pluck note or a drum.
usage: score.py OUT.wav"""
import sys, wave
import numpy as np

SR = 48000
BEAT = 60 / 124
BAR = 4 * BEAT
CUTS = [0, 1.94, 3.87, 4.84, 6.77, 7.74, 9.68, 10.65, 11.61, 12.58, 13.55, 14.03, 15.0, 15.97, 16.94, 17.9, 19.84]
SETUP, MILL, PROF, FIN = 10 * BEAT, 16 * BEAT, 24 * BEAT, 33 * BEAT
END = 45 * BEAT
DUR = END + 8 * BEAT
N = int(SR * DUR)
rng = np.random.default_rng(44)
DRY = np.zeros((2, N), np.float32); DUCK = np.zeros((2, N), np.float32); REV = np.zeros((2, N), np.float32)
SC = np.ones(N, np.float32)


def hz(m): return 440.0 * 2 ** ((m - 69) / 12)
def tt(n): return np.arange(n, dtype=np.float32) / SR
def snap(t): return round(t / (BEAT / 4)) * (BEAT / 4)


def add(sig, t0, g=1.0, pan=0.0, rev=0.2, duck=False):
    i = int(round(t0 * SR))
    if i >= N or i < 0: return
    sig = sig[:N - i] * g
    lr = (np.sqrt(0.5 * (1 - pan)), np.sqrt(0.5 * (1 + pan)))
    bus = DUCK if duck else DRY
    for c in range(2):
        bus[c, i:i + len(sig)] += sig * lr[c]
        REV[c, i:i + len(sig)] += sig * lr[c] * rev


def filt(x, lo=None, hi=None, bp=None):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR); m = np.ones_like(f)
    if hi: m /= np.sqrt(1 + (f / hi) ** 4)
    if lo: m /= np.sqrt(1 + (lo / np.maximum(f, 1e-3)) ** 4)
    if bp:
        m2 = np.zeros_like(f)
        for fc, bw, gn in bp: m2 += gn / (1 + ((f - fc) / bw) ** 2)
        m *= m2
    return np.fft.irfft(X * m, len(x)).astype(np.float32)


def saw(f, n, harm=30, det=0.0):
    t = tt(n); f = f * 2 ** (det / 1200); o = np.zeros(n, np.float32); ph = rng.uniform(0, 6)
    for h in range(1, harm + 1):
        if f * h > 16000: break
        o += np.sin(2 * np.pi * f * h * t + ph * h) / h
    return o * 0.6


# ------------------------------------------------------------- instruments
def kick(t0, g=1.0):
    n = int(0.4 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(48 + 110 * np.exp(-t * 40)) / SR) * np.exp(-t * 7)
    s += np.sin(2 * np.pi * 2500 * t) * np.exp(-t * 400) * 0.25
    add(np.tanh(s * 1.6).astype(np.float32), t0, g, 0, 0.03)
    i = int(t0 * SR); env = 1 - 0.65 * np.exp(-tt(int(0.3 * SR)) * 13)
    SC[i:i + len(env)] = np.minimum(SC[i:i + len(env)], env[:N - i])


def hat(t0, g=0.12, open_=False):
    n = int((0.2 if open_ else 0.06) * SR); t = tt(n)
    s = filt(rng.normal(0, 1, n).astype(np.float32), lo=7500) * np.exp(-t * (16 if open_ else 80))
    add(s, t0, g, rng.uniform(-0.4, 0.4), 0.08)


def clap(t0, g=0.4):
    n = int(0.4 * SR); t = tt(n)
    e = np.zeros(n, np.float32)
    for k, off in enumerate((0, 0.009, 0.018)):
        e += np.exp(-np.maximum(t - off, 0) * 120) * (t >= off) * (0.7 if k < 2 else 1)
    e += 0.4 * np.exp(-np.maximum(t - 0.018, 0) * 14) * (t >= 0.018)
    s = filt(rng.normal(0, 1, n).astype(np.float32), bp=[(1500, 900, 1.0), (3200, 1200, 0.5)]) * e
    add(s, t0, g, 0, 0.45)


def bass(t0, m, g=0.45, dur=None):
    dur = dur or BEAT / 2 * 0.95
    n = int(dur * SR); t = tt(n)
    s = filt(saw(hz(m), n, 24), hi=900) * np.exp(-t * 6) + np.sin(2 * np.pi * hz(m) * t) * 0.8
    s *= np.minimum(1, t / 0.004) * np.minimum(1, (dur - t) / 0.01)
    add(s.astype(np.float32), t0, g, 0, 0.02, duck=True)


def marimba(t0, m, g=0.25, pan=0.0):
    n = int(1.2 * SR); t = tt(n); f = hz(m)
    s = np.sin(2 * np.pi * f * t) * np.exp(-t * 5) + 0.4 * np.sin(2 * np.pi * f * 3.93 * t) * np.exp(-t * 18) \
        + 0.15 * np.sin(2 * np.pi * f * 9.2 * t) * np.exp(-t * 40)
    add((s * np.minimum(1, t * 900)).astype(np.float32), t0, g, pan, 0.35, duck=True)


def glass(t0, m, g=0.2, pan=0.0):
    n = int(1.8 * SR); t = tt(n); f = hz(m)
    idx = 1.6 * np.exp(-t * 6)
    s = np.sin(2 * np.pi * f * t + idx * np.sin(2 * np.pi * f * 2.0 * t)) * np.exp(-t * 3.2)
    s += 0.3 * np.sin(2 * np.pi * f * 1.003 * t) * np.exp(-t * 2.5)
    add((s * np.minimum(1, t * 1200)).astype(np.float32), t0, g, pan, 0.6)


def pad(t0, notes, dur, g=0.3):
    """airy 'aah' formant pad"""
    n = int(dur * SR); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-9, 0, 9): s += saw(hz(m), n, 40, d)
    s = filt(s, lo=150, bp=[(750, 260, 1.0), (1150, 300, 0.7), (2600, 500, 0.25), (300, 200, 0.5)])
    t = tt(n); e = np.minimum(1, t / 0.5) * np.minimum(1, (dur - t) / 0.4)
    s = s / (3 * len(notes)) * e * (0.85 + 0.15 * np.sin(2 * np.pi * 0.25 * t))
    add(s, t0, g, -0.4, 0.6, duck=True); add(np.roll(s, 900), t0, g, 0.4, 0.6, duck=True)


def tom(t0, m, g=0.3):
    n = int(0.5 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(hz(m) * (1 + 0.4 * np.exp(-t * 30))) / SR) * np.exp(-t * 9)
    add(s.astype(np.float32), t0, g, rng.uniform(-0.3, 0.3), 0.3)


def sub_hit(t0, g=1.0):
    n = int(3.0 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(38 + 70 * np.exp(-t * 11)) / SR) * np.exp(-t * 1.3)
    add(np.tanh(s * 1.4).astype(np.float32), t0, g, 0, 0.12)


# ------------------------------------------------------------- arrangement
CH = [([54, 57, 61], 42), ([50, 54, 57], 38), ([49, 52, 57], 45), ([52, 56, 59], 40)]  # F#m D A/C# E
ARP = [0, 1, 2, 1, 0, 2, 1, 2]
nb = int(np.ceil(DUR / BAR))
for b in range(nb):
    t0 = b * BAR
    notes, root = CH[b % 4]
    if t0 >= END: break
    pad(t0, [n_ + 12 for n_ in notes], BAR + 0.05, 0.22 if t0 < SETUP else 0.3)
    for k in range(8):
        tk = t0 + k * BEAT / 2
        if tk >= END - BEAT * 2 and tk < END: continue
        sparse = t0 < SETUP or (FIN <= t0 < FIN + 2 * BAR)
        if sparse and k % 2: continue
        marimba(tk, notes[ARP[k]] + 12, 0.22 if sparse else 0.16, 0.35 * np.sin(k * 1.3))
        if PROF <= t0 < FIN and k in (2, 6):
            glass(tk, notes[ARP[k]] + 24, 0.07, -0.3)
    # plucked bass on the off-8ths once the groove starts
    if SETUP <= t0 < END and not (FIN <= t0 < FIN + 2 * BAR):
        for k in range(4):
            bass(t0 + k * BEAT + BEAT / 2, root - 12 + (12 if k == 3 and t0 >= MILL else 0), 0.4)

# drums
b = 0
while True:
    tb = SETUP + b * BEAT
    if tb >= END - 1e-6: break
    breakdown = FIN <= tb < FIN + 2 * BAR
    if not breakdown:
        kick(tb, 0.8 if tb < MILL else 0.95)
        hat(tb + BEAT / 2, 0.11 if tb < MILL else 0.14, open_=tb >= MILL)
        if tb >= MILL and b % 2 == 1: clap(tb, 0.38)
        if tb >= MILL:
            for s_ in (0.25, 0.75): hat(tb + s_ * BEAT, 0.05)
    b += 1
# tonal tom fill + clap roll into the logo (no noise riser)
for k, m in enumerate([45, 45, 43, 43, 40, 40, 38, 38]):
    tom(END - 2 * BEAT + k * BEAT / 4, m, 0.22 + 0.04 * k)
for k in range(8):
    clap(END - BEAT + k * BEAT / 8, 0.06 + 0.05 * k)

# every picture cut is met by a musical note
def chord_at(t): return CH[int(t // BAR) % 4]


for c in CUTS[1:]:
    notes, root = chord_at(c + 0.01)
    glass(c, notes[0] + 24, 0.14, 0.2)
for h in (SETUP, MILL, PROF, FIN):
    sub_hit(h, 0.6)
    notes, _ = chord_at(h + 0.01)
    for m in notes: glass(h, m + 24, 0.06)

# logo: drop hit + chord stab, marimba run with the letter flips, glass ping on "Spare Parts"
sub_hit(END, 1.0); kick(END, 1.0); clap(END, 0.5)
for m, p in ((42, 0), (54, -0.3), (61, 0.3), (64, -0.2), (68, 0.2)):
    glass(END, m + 12, 0.12, p)
pad(END, [54, 61, 64, 68, 73], DUR - END, 0.38)
run = [66, 69, 73, 76, 78, 81]
for k, m in enumerate(run):
    marimba(END + 0.9 + k * 0.07, m, 0.2, -0.5 + k * 0.2)
glass(END + 1.6, 85, 0.16)
glass(END + 2.3, 90, 0.08)
bass(END, 30, 0.5, DUR - END - 0.2)


# ------------------------------------------------------------- mix
def reverb(x, sec=2.6, seed=0):
    r = np.random.default_rng(seed); n = int(sec * SR); t = tt(n)
    ir = filt(r.normal(0, 1, n).astype(np.float32) * np.exp(-t * 6.9 / sec), lo=250, hi=8000)
    ir[:int(0.018 * SR)] = 0
    m = len(x) + n
    return (np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)] / np.sqrt((ir ** 2).sum())).astype(np.float32)


mix = DRY + DUCK * SC + np.stack([reverb(REV[0], seed=1), reverb(REV[1], seed=2)]) * 0.28
mix = np.stack([filt(c, lo=30) for c in mix])
mix /= np.abs(mix).max() + 1e-9
mix = np.tanh(mix * 1.5) / np.tanh(1.5)
fade = np.ones(N, np.float32); nf = int(0.5 * SR); fade[-nf:] = np.linspace(1, 0, nf) ** 2
fade[:int(0.02 * SR)] = np.linspace(0, 1, int(0.02 * SR))
mix = mix * fade / np.abs(mix).max() * 0.89
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype(np.int16).tobytes())
print("wrote", sys.argv[1], f"{DUR:.3f}s")
