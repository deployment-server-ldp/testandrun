#!/usr/bin/env python3
"""Original score for Orchid spot #19 "Stepdown": 131 BPM acid breaks, A minor.
A syncopated breakbeat (kick, snare, ghost notes, shuffled hats), a squelchy acid bassline in
sixteenths whose filter opens over each section, a deep sub under it, rave-style chord stabs
and an airy pad. The intro (tool loading) runs the break and the acid line through a closed
filter; everything opens on the first section. Each section change gets a heavy impact on the
downbeat (kick + low boom + chord stab + a short crash); the logo gets a final impact and a held
chord. No whooshes or risers.
usage: score.py OUT.wav"""
import sys, wave
import numpy as np

SR = 48000
BEAT = 60 / 131
CUT_BEATS = [0, 4, 9, 14, 17, 20, 24, 28, 32, 38, 43]
SEC_BEATS = [4, 20, 32]      # indicator setup, machining starts, pocket close-up
ENDB = 52
END = ENDB * BEAT
DUR = 64 * BEAT
N = int(SR * DUR)
rng = np.random.default_rng(131)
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


def filt(x, lo=None, hi=None, bp=None, q4=4):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR); m = np.ones_like(f)
    if hi: m /= np.sqrt(1 + (f / hi) ** q4)
    if lo: m /= np.sqrt(1 + (lo / np.maximum(f, 1e-3)) ** 4)
    if bp: m *= sum(g / (1 + ((f - fc) / bw) ** 2) for fc, bw, g in bp)
    return np.fft.irfft(X * m, len(x)).astype(np.float32)


def saw(f, n, harm=40, det=0.0):
    t = tt(n); f = f * 2 ** (det / 1200); o = np.zeros(n, np.float32); ph = rng.uniform(0, 6)
    for h in range(1, harm + 1):
        if f * h > 14000: break
        o += np.sin(2 * np.pi * f * h * t + ph * h) / h
    return o * 0.6


# ------------------------------------------------------------- drums (DRUM bus; the intro is filtered later)
def kick(t0, g=0.85):
    n = int(0.3 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(50 + 130 * np.exp(-t * 30)) / SR) * np.exp(-t * 8.5)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=1800, hi=7000) * np.exp(-t * 240) * 0.3
    add(np.tanh(s * 1.8), t0, g, 0, 0.0, bus="drum")


def snare(t0, g=0.3, ghost=False):
    n = int((0.12 if ghost else 0.3) * SR); t = tt(n)
    s = np.sin(2 * np.pi * 200 * t) * np.exp(-t * 30) * 0.7
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=1500, hi=9500) * np.exp(-t * (40 if ghost else 17))
    add(np.tanh(s * 1.5).astype(np.float32), t0, g * (0.3 if ghost else 1), 0.05, 0.25, bus="drum")


def hat(t0, g=0.03, pan=0.25, open_=False):
    n = int((0.2 if open_ else 0.045) * SR); t = tt(n)
    s = filt(rng.normal(0, 1, n).astype(np.float32), lo=7000, hi=15000) * np.exp(-t * (18 if open_ else 110))
    add(s, t0, g, pan, 0.04, bus="drum")


def crash(t0, g=0.06):
    n = int(1.4 * SR); t = tt(n)
    s = filt(rng.normal(0, 1, n).astype(np.float32), lo=4000, hi=13000) * np.exp(-t * 3.2) * np.minimum(1, t / 0.002)
    add(s, t0, g, -0.2, 0.3, bus="drum")


def boom(t0, g=0.8):
    n = int(1.8 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(34 + 80 * np.exp(-t * 9)) / SR) * np.exp(-t * 2.2)
    add(np.tanh(s * 1.7).astype(np.float32), t0, g, 0, 0.12, bus="drum")


# ------------------------------------------------------------- tonal
def acid(t0, m, dur, cut, g=0.12, accent=False, slide_from=None):
    n = int(dur * SR); t = tt(n)
    f = np.full(n, hz(m), np.float32)
    if slide_from is not None: f = hz(m) * 2 ** ((slide_from - m) * np.exp(-t / 0.03) / 12)
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = np.zeros(n, np.float32)
    for h in range(1, 40):
        if hz(m) * h > 12000: break
        s += np.sin(h * ph) / h
    env = np.exp(-t * (14 if accent else 22))
    c_hi = cut * (2.2 if accent else 1.6)
    bright = filt(s, hi=c_hi, bp=[(c_hi, c_hi * 0.12, 3.5 if accent else 2.5)], q4=8)
    dark = filt(s, hi=cut * 0.6, q4=8)
    o = bright * env + dark * (1 - env)
    o *= np.minimum(1, t / 0.002) * np.minimum(1, (dur - t) / 0.006)
    add(np.tanh(o * 2.5).astype(np.float32) * 0.5, t0, g * (1.25 if accent else 1), 0.05, 0.12)


def sub(t0, m, dur, g=0.26):
    n = int(dur * SR); t = tt(n)
    s = np.sin(2 * np.pi * hz(m) * t) * np.minimum(1, t / 0.01) * np.minimum(1, (dur - t) / 0.03)
    add(s.astype(np.float32), t0, g, 0, 0.0, bus="bass")


def stab(t0, notes, g=0.07, dur=0.35):
    n = int(dur * SR); t = tt(n); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-12, 0, 12): s += saw(hz(m), n, 30, d)
    s = filt(s / (3 * len(notes)), lo=200, hi=5000) * np.exp(-t * 7) * np.minimum(1, t / 0.003)
    add(s, t0, g, -0.2, 0.6); add(np.roll(s, 300), t0, g, 0.2, 0.6)


def pad(t0, notes, dur, g=0.035):
    n = int(dur * SR); s = np.zeros(n, np.float32); t = tt(n)
    for m in notes:
        for d in (-10, 0, 10): s += saw(hz(m), n, 16, d)
    s = filt(s, lo=200, hi=2400) / (3 * len(notes))
    s *= np.minimum(1, t / 0.7) * np.minimum(1, (dur - t) / 0.5)
    add(s, t0, g, -0.4, 0.8); add(np.roll(s, 900), t0, g, 0.4, 0.8)


# ------------------------------------------------------------- arrangement: Am - F - C - G, one bar each
PROG = [(45, [57, 60, 64, 67]), (41, [57, 60, 65, 69]), (48, [55, 60, 64, 67]), (43, [55, 59, 62, 67])]
S1, S2, S3 = SEC_BEATS


def chord_at(b): return PROG[int(b // 4) % 4]


# acid line: 16 steps per bar, (semitones above root, accent, slide)
ACID = [(0, 1, 0), (12, 0, 0), (0, 0, 0), (3, 0, 1), (0, 1, 0), (7, 0, 0), (12, 0, 1), (10, 0, 0),
        (0, 1, 0), (0, 0, 0), (15, 1, 0), (12, 0, 1), (7, 0, 0), (0, 0, 0), (10, 1, 1), (12, 0, 0)]
for b0 in range(0, ENDB, 4):
    root, ch = chord_at(b0)
    # filter opens across each section
    if b0 < S1: cut = 380
    else:
        prev = max(s for s in SEC_BEATS if s <= b0)
        nxt = min([s for s in SEC_BEATS if s > b0] + [ENDB])
        cut = 600 + 1800 * (b0 - prev) / max(nxt - prev, 1)
    prev_m = None
    for k, (iv, acc, sl) in enumerate(ACID):
        m = root - 12 + iv + 12
        acid(bt(b0 + k / 4), m, BEAT / 4 * (1.6 if sl else 0.85), cut, 0.12, bool(acc), prev_m if sl else None)
        prev_m = m
    sub(bt(b0), root - 12, bt(1.4), 0.26); sub(bt(b0 + 1.75), root - 12, bt(0.7), 0.22)
    sub(bt(b0 + 2.5), root - 12, bt(1.4), 0.24)
    pad(bt(b0), [m - 12 for m in ch], bt(4) + 0.4, 0.03 if b0 < S2 else 0.04)
    if b0 >= S2:
        stab(bt(b0 + 0.75), ch, 0.045); stab(bt(b0 + 2.75), ch, 0.04)

# breakbeat
BREAK_K = (0, 1.75, 2.5)
BREAK_S = (1, 3)
GHOST = (1.75 + 0.5, 3.75)
for b16 in range(0, ENDB * 4):
    b = b16 / 4; rel = b % 4; pos = b16 % 4
    if rel in BREAK_K: kick(bt(b), 0.85 if rel == 0 else 0.7)
    if rel in BREAK_S: snare(bt(b), 0.32)
    if rel in GHOST: snare(bt(b), 0.32, ghost=True)
    sw = 0.06 * BEAT if pos % 2 else 0
    if pos in (0, 2): hat(bt(b) + sw, 0.028, 0.25)
    elif b >= S1: hat(bt(b) + 0.04 * BEAT, 0.014, -0.25)
    if rel == 3.5 and int(b // 4) % 2 == 1: hat(bt(b), 0.035, 0.1, open_=True)

# section impacts on the downbeat
for sb in SEC_BEATS:
    root, ch = chord_at(sb)
    kick(bt(sb), 0.9); boom(bt(sb), 0.8); crash(bt(sb), 0.055)
    stab(bt(sb), [m + 12 for m in ch], 0.09, 0.6)
# a stab accent on the tilt cuts
for cb in (14, 28, 38):
    root, ch = chord_at(cb)
    stab(bt(cb), ch, 0.05, 0.3)

# logo
kick(END, 0.9); boom(END, 1.0); crash(END, 0.06)
stab(END, [69, 72, 76, 79], 0.1, 0.8)
pad(END, [45, 57, 60, 64, 67, 71], DUR - END, 0.08)
sub(END, 33, 3.2, 0.3)
for k, m in enumerate([57, 64, 69, 72]):
    acid(END + 0.9 + k * 0.23, m, 0.4, 1400, 0.08, k == 3)


# ------------------------------------------------------------- mix
def reverb(x, sec=2.2, seed=0):
    r = np.random.default_rng(seed); n = int(sec * SR); t = tt(n)
    ir = filt(r.normal(0, 1, n).astype(np.float32) * np.exp(-t * 6.9 / sec), lo=250, hi=7000)
    ir[:int(0.02 * SR)] = 0
    m = len(x) + n
    return (np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)] / np.sqrt((ir ** 2).sum())).astype(np.float32)


# intro: the whole groove through a closed low-pass, opening on the first section
i1 = int(bt(S1) * SR)
for bus in (DRUM, DRY):
    for c in range(2):
        seg = bus[c, :i1].copy()
        bus[c, :i1] = filt(seg, hi=1100) * 1.15
duck = np.ones(N, np.float32)
for b0 in range(0, ENDB, 4):
    for off in BREAK_K:
        i = int(bt(b0 + off) * SR); n = int(BEAT * 0.6 * SR)
        seg = 1 - 0.35 * np.exp(-np.arange(min(n, N - i)) / (0.06 * SR))
        duck[i:i + len(seg)] = np.minimum(duck[i:i + len(seg)], seg)
drums = np.stack([np.tanh(c * 1.25) for c in DRUM])
mix = DRY * (0.55 + 0.45 * duck) + BASS * (0.6 + 0.4 * duck) + drums + np.stack([reverb(REV[0], seed=1), reverb(REV[1], seed=2)]) * 0.22
mix = np.stack([filt(c, lo=28, hi=16000) for c in mix])
mix /= np.abs(mix).max() + 1e-9
mix = np.tanh(mix * 2.1) / np.tanh(2.1)
fade = np.ones(N, np.float32); nf = int(0.8 * SR); fade[-nf:] = np.linspace(1, 0, nf) ** 2
fade[:int(0.01 * SR)] = np.linspace(0, 1, int(0.01 * SR))
mix = mix * fade / np.abs(mix).max() * 0.89
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype(np.int16).tobytes())
print("wrote", sys.argv[1], f"{DUR:.3f}s")
