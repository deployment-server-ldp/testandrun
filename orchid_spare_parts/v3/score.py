#!/usr/bin/env python3
"""Original score for Orchid spot #2 - "precision clock": 112 BPM, A minor.
Tick-tock clockwork percussion, FM bells, 808 sub, warm string pad. No whooshes:
transitions are carried by the rhythm, chapter starts by tonal hits. usage: score.py OUT.wav"""
import sys, wave
import numpy as np

SR = 48000
BEAT = 60 / 112
BAR = 4 * BEAT
DUR = 22.5
N = int(SR * DUR)
CH2, CH3, END = 5 * BEAT, 27 * BEAT, 34 * BEAT  # chapter 02, chapter 03, logo card
rng = np.random.default_rng(5)
L = np.zeros(N, np.float32); R = np.zeros(N, np.float32)
RV = np.zeros((2, N), np.float32)
SC = np.ones(N, np.float32)  # sidechain envelope


def hz(m): return 440.0 * 2 ** ((m - 69) / 12)
def tt(n): return np.arange(n, dtype=np.float32) / SR


def add(sig, t0, g=1.0, pan=0.0, rev=0.0, duck=False):
    i = int(t0 * SR)
    if i >= N: return
    sig = sig[:N - i]
    gl, gr = g * np.sqrt(0.5 * (1 - pan)), g * np.sqrt(0.5 * (1 + pan))
    tgt = (DL, DR) if duck else (L, R)
    tgt[0][i:i + len(sig)] += sig * gl; tgt[1][i:i + len(sig)] += sig * gr
    if rev:
        RV[0, i:i + len(sig)] += sig * gl * rev; RV[1, i:i + len(sig)] += sig * gr * rev


DL = np.zeros(N, np.float32); DR = np.zeros(N, np.float32)  # ducked bus (pad, bass, bells)


def filt(x, lo=None, hi=None):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR); m = np.ones_like(f)
    if hi: m /= np.sqrt(1 + (f / hi) ** 4)
    if lo: m /= np.sqrt(1 + (lo / np.maximum(f, 1e-3)) ** 4)
    return np.fft.irfft(X * m, len(x)).astype(np.float32)


def saw(f, n, harm=20, det=0.0):
    t = tt(n); f = f * 2 ** (det / 1200); o = np.zeros(n, np.float32); ph = rng.uniform(0, 6)
    for h in range(1, harm + 1):
        if f * h > 18000: break
        o += np.sin(2 * np.pi * f * h * t + ph * h) / h
    return o * 0.6


# --------------------------------------------------------------- voices
def tick(t0, g=0.2, f=4200, pan=0.0):
    n = int(0.04 * SR); t = tt(n)
    s = (np.sin(2 * np.pi * f * t) + 0.6 * np.sin(2 * np.pi * f * 1.51 * t)) * np.exp(-t * 230)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=6000) * np.exp(-t * 400) * 0.4
    add(s, t0, g, pan, 0.15)


def kick808(t0, g=1.0, note=33, length=0.9):
    n = int(length * SR); t = tt(n)
    f = hz(note) + 120 * np.exp(-t * 35)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 3.2)
    s += np.exp(-t * 300) * 0.4 * np.sin(2 * np.pi * 1800 * t)
    add(np.tanh(s * 1.8) * 0.8, t0, g)
    i = int(t0 * SR); env = 1 - 0.6 * np.exp(-tt(int(0.35 * SR)) * 10)
    SC[i:i + len(env)] = np.minimum(SC[i:i + len(env)], env[:N - i])


def snap(t0, g=0.5):
    n = int(0.35 * SR); t = tt(n)
    nz = filt(rng.normal(0, 1, n).astype(np.float32), lo=1200, hi=7000)
    e = np.exp(-t * 35) + 0.5 * np.exp(-np.maximum(t - 0.012, 0) * 40) * (t > 0.012)
    add(nz * e * 0.7, t0, g, rng.uniform(-0.15, 0.15), 0.45)


def shaker(t0, g=0.1):
    n = int(0.09 * SR); t = tt(n)
    s = filt(rng.normal(0, 1, n).astype(np.float32), lo=8000) * np.sin(np.pi * t / t[-1]) ** 2
    add(s, t0, g, rng.uniform(-0.5, 0.5), 0.1)


def bell(t0, m, g=0.3, dur=1.6, pan=0.0):
    """two-operator FM bell"""
    n = int(dur * SR); t = tt(n); f = hz(m)
    idx = 2.2 * np.exp(-t * 3)
    s = np.sin(2 * np.pi * f * t + idx * np.sin(2 * np.pi * f * 3.5 * t)) * np.exp(-t * 2.6)
    s *= np.minimum(1, t * 400)
    add(s.astype(np.float32), t0, g, pan, 0.55, duck=True)


def pad(t0, notes, dur, g=0.4):
    n = int(dur * SR); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-8, 0, 8): s += saw(hz(m), n, 16, d)
    s = filt(s, lo=120, hi=1600) / (3 * len(notes))
    t = tt(n); e = np.minimum(1, t / 0.35) * np.minimum(1, (dur - t) / 0.3)
    add(s * e, t0, g, -0.35, 0.6, duck=True); add(np.roll(s, 600) * e, t0, g, 0.35, 0.6, duck=True)


def bass(t0, m, dur, g=0.5):
    n = int(dur * SR); t = tt(n)
    s = np.sin(2 * np.pi * hz(m) * t) + 0.25 * np.sin(2 * np.pi * hz(m) * 2 * t)
    e = np.minimum(1, t / 0.02) * np.minimum(1, (dur - t) / 0.05)
    add((s * e).astype(np.float32), t0, g, duck=True)


def thump(t0, g=1.0):
    """tonal story hit: sub drop + felt-like body + bright metallic ping (no noise sweep)"""
    n = int(3.0 * SR); t = tt(n)
    f = 36 + 70 * np.exp(-t * 10)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 1.4)
    body = np.tanh(3 * np.sin(2 * np.pi * np.cumsum(70 + 50 * np.exp(-t * 18)) / SR)) * np.exp(-t * 6) * 0.35
    add((s + body).astype(np.float32), t0, g, 0, 0.3)
    for r_, a_ in ((1, 1), (2.76, 0.5), (5.4, 0.3)):
        add((np.sin(2 * np.pi * 880 * r_ * t) * np.exp(-t * (3 + r_)) * a_ * 0.12).astype(np.float32), t0, g, 0.2, 0.8)


# --------------------------------------------------------------- arrangement
CHORDS = [([57, 60, 64], 45), ([53, 57, 60], 41), ([48, 52, 55], 36), ([55, 59, 62], 43)]  # Am F C G
ARP = [0, 1, 2, 1, 2, 3, 2, 1]

nbars = int(np.ceil(DUR / BAR))
for b in range(nbars):
    t0 = b * BAR
    notes, root = CHORDS[b % 4]
    if t0 < END:
        pad(t0, notes, BAR + 0.05, 0.3 if t0 < CH2 else 0.4)
        bass(t0, root - 12 if t0 >= CH2 else root, BAR - 0.02, 0.0 if t0 < CH2 else 0.45)
        # bell arpeggio (8ths); sparse in chapter 1, full afterwards
        for k in range(8):
            tk = t0 + k * BEAT / 2
            if tk >= END - BEAT: break
            if t0 < CH2 and k % 2: continue
            m = notes[ARP[k] % 3] + (12 if ARP[k] == 3 else 0) + 12
            bell(tk, m, 0.16 if t0 < CH2 else 0.12, 1.2, 0.4 * np.sin(k))

# clockwork: tick-tock 8ths throughout, accent on beats
for k in range(int(END / (BEAT / 2))):
    tk = k * BEAT / 2
    tick(tk, 0.18 if k % 2 == 0 else 0.1, 4200 if k % 2 == 0 else 3100, -0.3 if k % 2 else 0.3)
# drums from chapter 02
b = 0
while True:
    tb = CH2 + b * BEAT
    if tb >= END - 2 * BEAT: break
    if b % 4 in (0, 2) or (b % 8 == 7):
        kick808(tb, 0.9 if b % 4 == 0 else 0.7)
    if b % 2 == 1:
        snap(tb, 0.45)
    if tb >= 12 * BEAT:
        for s_ in range(4): shaker(tb + s_ * BEAT / 4, 0.09 if s_ % 2 else 0.05)
    b += 1
# pre-logo lift: two beats of ticks doubling up (16ths -> 32nds) over held bells
for k in range(16):
    tick(END - 2 * BEAT + k * BEAT / 8, 0.08 + 0.12 * k / 16, 3600 + k * 60)

# story hits
thump(CH2, 0.8)
thump(CH3, 0.8)
bell(CH3, 76, 0.25, 2.0)
# logo card
thump(END, 1.1)
for m, p in ((57, -0.3), (64, 0.0), (69, 0.3), (72, 0.1)):
    bell(END, m, 0.22, 3.5, p)
pad(END, [45, 52, 57, 60, 64], DUR - END, 0.5)
bass(END, 33, DUR - END - 0.1, 0.4)
tick(END + 0.95, 0.25, 1500)       # red bar lands
for n in range(6): tick(END + 1.15 + n * 0.055, 0.1, 2200 + n * 150)  # ORCHID letters
bell(END + 1.75, 81, 0.12, 2.0)    # "Spare Parts"
bell(END + 2.45, 88, 0.06, 1.5)    # glint

# --------------------------------------------------------------- mix
def reverb(x, sec=2.4, seed=0):
    r = np.random.default_rng(seed); n = int(sec * SR); t = tt(n)
    ir = filt(r.normal(0, 1, n).astype(np.float32) * np.exp(-t * 6.9 / sec), lo=250, hi=7000)
    ir[:int(0.015 * SR)] = 0
    m = len(x) + n
    return (np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)] / np.sqrt((ir ** 2).sum())).astype(np.float32)


mix = np.stack([L + DL * SC + reverb(RV[0], seed=1) * 0.3, R + DR * SC + reverb(RV[1], seed=2) * 0.3])
mix = np.stack([filt(c, lo=30) for c in mix])
mix /= np.abs(mix).max() + 1e-9
mix = np.tanh(mix * 1.5) / np.tanh(1.5)
fade = np.ones(N, np.float32); nf = int(0.5 * SR); fade[-nf:] = np.linspace(1, 0, nf) ** 2
mix *= fade
mix = mix / np.abs(mix).max() * 0.89
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype(np.int16).tobytes())
print("wrote", sys.argv[1])
