#!/usr/bin/env python3
"""Original score for Orchid spot #20 "Carousel" (factory tour): 120 BPM synthwave, C minor.
Driving kick, a big gated-reverb snare on 2 and 4, a pulsing octave bass in sixteenths, a lush
detuned pad, a sixteenth-note arpeggio and, from the laser section on, a singing saw lead.
The CNC-department walk-in is pad + arp + bass pulse + kick; the full drums arrive with the
machining floor. Each department change (machining, laser, assembly, store) gets a tom fill into
the downbeat and a hit (low boom, gated snare, bright chord stab); the shorter cuts get a soft
tom tick. The logo gets a final hit and a held chord. No whooshes or risers.
usage: score.py OUT.wav"""
import sys, wave
import numpy as np

SR = 48000
BEAT = 60 / 120
CUT_BEATS = [0, 8, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81, 84, 88, 89,
             92, 95, 98, 101, 103, 107, 108, 109, 112, 115, 118, 121, 125, 128]
SEC_BEATS = [24, 72, 88, 112]     # machining floor, laser cutting, assembly hall, store department
ENDB = 132
END = ENDB * BEAT
DUR = 144 * BEAT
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


# ------------------------------------------------------------- drums
def kick(t0, g=0.8):
    n = int(0.32 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(50 + 110 * np.exp(-t * 28)) / SR) * np.exp(-t * 8)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=1500, hi=6000) * np.exp(-t * 220) * 0.2
    add(np.tanh(s * 1.6), t0, g, 0, 0.0, bus="drum")


def gsnare(t0, g=0.3):
    """80s snare with a gated reverb tail (noise burst cut off sharply)."""
    n = int(0.42 * SR); t = tt(n)
    s = np.sin(2 * np.pi * 185 * t) * np.exp(-t * 26) * 0.7
    body = filt(rng.normal(0, 1, n).astype(np.float32), lo=900, hi=8000)
    gate = np.where(t < 0.30, 1.0, np.exp(-(t - 0.30) * 90))
    s += body * (0.35 + 0.65 * np.exp(-t * 20)) * gate
    add(np.tanh(s * 1.3).astype(np.float32), t0, g, 0.0, 0.12, bus="drum")


def hat(t0, g=0.025, pan=0.25):
    n = int(0.05 * SR); t = tt(n)
    add(filt(rng.normal(0, 1, n).astype(np.float32), lo=7000, hi=15000) * np.exp(-t * 90), t0, g, pan, 0.05, bus="drum")


def tom(t0, m, g=0.22, pan=0.0, dec=7):
    n = int(0.6 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(hz(m) * (1 + 0.5 * np.exp(-t * 20))) / SR) * np.exp(-t * dec)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=300, hi=3500) * np.exp(-t * 45) * 0.3
    add(np.tanh(s * 1.3).astype(np.float32), t0, g, pan, 0.35, bus="drum")


def boom(t0, g=0.8):
    n = int(1.8 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(36 + 70 * np.exp(-t * 8)) / SR) * np.exp(-t * 2.0)
    add(np.tanh(s * 1.6).astype(np.float32), t0, g, 0, 0.15, bus="drum")


# ------------------------------------------------------------- tonal
def pulse_bass(t0, m, dur, g=0.2):
    n = int(dur * SR); t = tt(n)
    s = saw(hz(m), n, 20) + 0.5 * np.sin(2 * np.pi * hz(m) * t)
    s = filt(s, hi=1000) * np.exp(-t * 9) * np.minimum(1, t / 0.002) * np.minimum(1, (dur - t) / 0.01)
    add(np.tanh(s * 1.8).astype(np.float32), t0, g, 0, 0.02, bus="bass")


def pad(t0, notes, dur, g=0.045, att=0.5):
    n = int(dur * SR); s = np.zeros(n, np.float32); t = tt(n)
    for m in notes:
        for d in (-14, -5, 5, 14): s += saw(hz(m), n, 18, d)
    s = filt(s, lo=150, hi=2600) / (4 * len(notes))
    s *= np.minimum(1, t / att) * np.minimum(1, (dur - t) / 0.4)
    add(s, t0, g, -0.45, 0.8); add(np.roll(s, 1100), t0, g, 0.45, 0.8)


def arp(t0, m, g=0.035, pan=0.0):
    n = int(0.22 * SR); t = tt(n)
    s = saw(hz(m), n, 24, 4) * 0.5 + np.sign(np.sin(2 * np.pi * hz(m) * t)) * 0.25
    s = filt(s, lo=300, hi=3800) * np.exp(-t * 16) * np.minimum(1, t / 0.002)
    add(s.astype(np.float32), t0, g, pan, 0.4)


def lead(t0, m, dur, g=0.05, slide_from=None):
    n = int(dur * SR); t = tt(n)
    f = hz(m) * (1 + 0.007 * np.sin(2 * np.pi * 5.5 * t) * np.minimum(1, t / 0.25))
    if slide_from is not None: f = f * 2 ** ((slide_from - m) * np.exp(-t / 0.05) / 12)
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = sum(np.sin(h * ph) / h for h in range(1, 16))
    s = filt(s.astype(np.float32), hi=3500) * np.minimum(1, t / 0.02) * np.minimum(1, (dur - t) / 0.08)
    add(s, t0, g, 0.1, 0.55)


def stab(t0, notes, g=0.07, dur=0.6):
    n = int(dur * SR); t = tt(n); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-8, 8): s += saw(hz(m), n, 28, d)
    s = filt(s / (2 * len(notes)), lo=200, hi=6000) * np.exp(-t * 5) * np.minimum(1, t / 0.003)
    add(s, t0, g, -0.2, 0.6); add(np.roll(s, 400), t0, g, 0.2, 0.6)


# ------------------------------------------------------------- arrangement: Cm - Ab - Eb - Bb, one bar each
PROG = [(36, [60, 63, 67, 70]), (32, [60, 63, 68, 72]), (39, [58, 63, 67, 70]), (34, [58, 62, 65, 70])]
MACH, LASER, ASSY, STORE = SEC_BEATS


def chord_at(b): return PROG[int(b // 4) % 4]


for b0 in range(0, ENDB, 4):
    root, ch = chord_at(b0)
    lift = 1.0 if b0 < LASER else 1.1
    pad(bt(b0), [m - 12 for m in ch], bt(4) + 0.4, (0.05 if b0 < MACH else 0.045) * lift)
    for k in range(16):
        m = root + (12 if k % 2 else 0)
        pulse_bass(bt(b0 + k / 4), m, BEAT / 4 * 0.9, (0.18 if b0 < MACH else 0.21) * (1.15 if k % 4 == 0 else 1))
    # arpeggio: chord tones up two octaves, sixteenths
    tones = [ch[0], ch[1], ch[2], ch[3], ch[2] + 12, ch[3], ch[1] + 12, ch[2]]
    for k in range(16):
        arp(bt(b0 + k / 4), tones[k % 8] + 12, (0.032 if k % 4 else 0.04) * lift, (-0.35, 0.35)[k % 2])

# lead melody from the laser section, an 8-bar phrase
PHRASE = [(0, 75, 1.5), (1.5, 74, 0.5), (2, 72, 1.0), (3, 70, 1.0), (4, 72, 2.0), (6, 75, 1.0), (7, 77, 1.0),
          (8, 79, 1.5), (9.5, 77, 0.5), (10, 75, 1.0), (11, 72, 1.0), (12, 70, 2.5), (14.5, 72, 0.5), (15, 74, 1.0)]
for b0 in range(LASER, ENDB - 2, 16):
    prev = None
    for off, m, du in PHRASE:
        if b0 + off >= ENDB - 0.5: break
        lead(bt(b0 + off), m, bt(du) * 0.95, 0.05 if b0 < STORE else 0.058, prev if abs(off - round(off)) > 0 else None)
        prev = m

# drums
for b8 in range(0, ENDB * 2):
    b = b8 / 2
    rel = b % 4
    if rel == int(rel): kick(bt(b), 0.8 if b >= MACH else 0.65)
    if b < MACH:
        if b8 % 2: hat(bt(b), 0.02)
        continue
    if rel in (1, 3): gsnare(bt(b), 0.3)
    hat(bt(b), 0.026 if b8 % 2 else 0.016, (0.25, -0.25)[b8 % 2])

# department hits: a tom fill on the last beat into each, then the hit on the downbeat
for sb in SEC_BEATS + [ENDB]:
    for k, off in enumerate((-1.0, -0.75, -0.5, -0.25)):
        tom(bt(sb + off), (55, 50, 47, 43)[k], 0.16 + 0.025 * k, (0.35, 0.12, -0.12, -0.35)[k])
for sb in SEC_BEATS:
    root, ch = chord_at(sb)
    boom(bt(sb), 0.8); gsnare(bt(sb), 0.32)
    stab(bt(sb), [m + 12 for m in ch], 0.08)
# a soft tom tick on the other cuts (they fall every three beats, a light cross-rhythm)
for cb in CUT_BEATS:
    if cb not in SEC_BEATS and cb > 0: tom(bt(cb), 52, 0.09, 0.3, dec=14)

# logo
boom(END, 1.0); kick(END, 0.8); gsnare(END, 0.32)
stab(END, [72, 75, 79, 82], 0.09, 1.0)
pad(END, [48, 55, 60, 63, 67, 70], DUR - END, 0.09, 0.3)
pulse_bass(END, 24 + 12, 2.5, 0.25)
for k, m in enumerate([72, 75, 79, 82, 84, 87]):
    arp(END + 0.6 + k * 0.125, m, 0.04, (-0.3, 0.3)[k % 2])
lead(END + 1.4, 79, 2.4, 0.05)


# ------------------------------------------------------------- mix
def reverb(x, sec=2.6, seed=0):
    r = np.random.default_rng(seed); n = int(sec * SR); t = tt(n)
    ir = filt(r.normal(0, 1, n).astype(np.float32) * np.exp(-t * 6.9 / sec), lo=250, hi=7000)
    ir[:int(0.02 * SR)] = 0
    m = len(x) + n
    return (np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)] / np.sqrt((ir ** 2).sum())).astype(np.float32)


duck = np.ones(N, np.float32)
for beat in range(0, ENDB):
    i = int(bt(beat) * SR); n = int(BEAT * SR)
    seg = 1 - 0.35 * np.exp(-np.arange(min(n, N - i)) / (0.08 * SR))
    duck[i:i + len(seg)] = np.minimum(duck[i:i + len(seg)], seg)
drums = np.stack([np.tanh(c * 1.2) for c in DRUM])
mix = DRY * (0.55 + 0.45 * duck) + BASS * (0.6 + 0.4 * duck) + drums + np.stack([reverb(REV[0], seed=1), reverb(REV[1], seed=2)]) * 0.25
mix = np.stack([filt(c, lo=28, hi=16000) for c in mix])
mix /= np.abs(mix).max() + 1e-9
mix = np.tanh(mix * 2.0) / np.tanh(2.0)
fade = np.ones(N, np.float32); nf = int(0.9 * SR); fade[-nf:] = np.linspace(1, 0, nf) ** 2
fade[:int(0.01 * SR)] = np.linspace(0, 1, int(0.01 * SR))
mix = mix * fade / np.abs(mix).max() * 0.89
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype(np.int16).tobytes())
print("wrote", sys.argv[1], f"{DUR:.3f}s")
