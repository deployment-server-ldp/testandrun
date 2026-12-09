#!/usr/bin/env python3
"""Original score for Orchid spot #6 "Orbit": 104 BPM, D minor, hybrid percussive cinematic.
Taiko ensemble, metallic anvil backbeat, 16th-note synth pulse, marimba hits on every cut,
low brass stabs on chapter words, strings for the finished part, bell arpeggio for the logo.
No whooshes or risers: every cut lands on a drum or a note.
usage: score.py OUT.wav"""
import sys, wave
import numpy as np

SR = 48000
BEAT = 60 / 104
BAR = 4 * BEAT
CUT_BEATS = [0, 4, 7, 11, 13, 17, 19, 23, 25, 27, 31]
CHAP_BEATS = [0, 4, 7, 13, 27]  # TURNING, BORING, GROOVING, FLUTE MILLING, FINISHED
END = 34 * BEAT
DUR = 42 * BEAT
N = int(SR * DUR)
rng = np.random.default_rng(104)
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


def filt(x, lo=None, hi=None):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR); m = np.ones_like(f)
    if hi: m /= np.sqrt(1 + (f / hi) ** 4)
    if lo: m /= np.sqrt(1 + (lo / np.maximum(f, 1e-3)) ** 4)
    return np.fft.irfft(X * m, len(x)).astype(np.float32)


def saw(f, n, harm=24, det=0.0):
    t = tt(n); f = f * 2 ** (det / 1200); o = np.zeros(n, np.float32); ph = rng.uniform(0, 6)
    for h in range(1, harm + 1):
        if f * h > 15000: break
        o += np.sin(2 * np.pi * f * h * t + ph * h) / h
    return o * 0.6


def lp_sweep(x, f0, f1):
    """time-varying one-pole low-pass (cutoff glides f0 -> f1)"""
    fc = np.geomspace(f0, f1, len(x)).astype(np.float32)
    a = np.exp(-2 * np.pi * fc / SR)
    y = np.zeros_like(x); s = 0.0
    for i in range(len(x)):
        s = a[i] * s + (1 - a[i]) * x[i]; y[i] = s
    return y


# ------------------------------------------------------------- instruments
def taiko(t0, g=0.8, m=31, pan=0.0):
    n = int(1.1 * SR); t = tt(n)
    f = hz(m) * (1 + 0.6 * np.exp(-t * 28))
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 4.5)
    s += 0.35 * np.sin(2 * np.pi * np.cumsum(f * 1.58) / SR) * np.exp(-t * 9)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=80, hi=1800) * np.exp(-t * 32) * 0.5
    add(np.tanh(s * 1.5).astype(np.float32), t0, g, pan, 0.3, bus="drum")


def anvil(t0, g=0.22, pan=0.1):
    """metallic backbeat: inharmonic FM partials + click"""
    n = int(0.7 * SR); t = tt(n); s = np.zeros(n, np.float32)
    for r, a, d in ((1.0, 1, 9), (2.76, 0.6, 12), (5.4, 0.4, 18), (8.93, 0.25, 26)):
        s += a * np.sin(2 * np.pi * 820 * r * t) * np.exp(-t * d)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=1500, hi=9000) * np.exp(-t * 60) * 0.8
    add(s * 0.5, t0, g, pan, 0.3, bus="drum")


def shaker(t0, g=0.05):
    n = int(0.06 * SR); t = tt(n)
    e = np.minimum(1, t / 0.012) * np.exp(-t * 55)
    add(filt(rng.normal(0, 1, n).astype(np.float32), lo=5000, hi=12000) * e, t0, g, rng.uniform(-0.4, 0.4), 0.05, bus="drum")


def pulse(t0, m, g=0.1, cut=1400, dur=None):
    dur = dur or BEAT / 4 * 0.9
    n = int(dur * SR); t = tt(n)
    s = saw(hz(m), n, 30, -6) + saw(hz(m), n, 30, 6)
    s = filt(s, hi=cut) * np.exp(-t * 14) * np.minimum(1, t / 0.002)
    add(s, t0, g, 0.0, 0.12)


def sub(t0, m, g=0.35, dur=BAR):
    n = int(dur * SR); t = tt(n)
    s = np.sin(2 * np.pi * hz(m) * t) * np.minimum(1, t / 0.01) * np.minimum(1, (dur - t) / 0.05)
    add(s.astype(np.float32), t0, g, 0, 0.0)


def marimba(t0, m, g=0.16, pan=0.0):
    n = int(1.4 * SR); t = tt(n); f = hz(m)
    s = np.sin(2 * np.pi * f * t) * np.exp(-t * 4) + 0.3 * np.sin(2 * np.pi * f * 3.93 * t) * np.exp(-t * 18)
    s *= np.minimum(1, t / 0.001)
    add(s.astype(np.float32), t0, g, pan, 0.4)


def bell(t0, m, g=0.1, pan=0.0):
    n = int(2.6 * SR); t = tt(n); f = hz(m)
    s = np.sin(2 * np.pi * f * t + 1.6 * np.exp(-t * 3) * np.sin(2 * np.pi * f * 3.5 * t)) * np.exp(-t * 1.8)
    add(s.astype(np.float32), t0, g, pan, 0.6)


def brass(t0, notes, g=0.3, dur=1.6):
    """low brass stab: detuned saws with a fast-opening, slow-closing filter"""
    n = int(dur * SR); t = tt(n); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-9, 0, 9): s += saw(hz(m), n, 30, d)
    s /= 3 * len(notes)
    env = np.minimum(1, t / 0.02) * np.exp(-t * 2.2)
    cutoff = 300 + 2600 * np.exp(-t * 5)
    y = np.zeros_like(s); st = 0.0
    a = np.exp(-2 * np.pi * cutoff / SR)
    for i in range(n):
        st = a[i] * st + (1 - a[i]) * s[i]; y[i] = st
    add(np.tanh(y * env * 3) * 0.5, t0, g, 0, 0.35)


def strings(t0, notes, dur, g=0.22, att=0.9):
    n = int(dur * SR); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-7, 0, 7): s += saw(hz(m), n, 16, d)
    t = tt(n); e = np.minimum(1, t / att) * np.minimum(1, (dur - t) / 0.5)
    s = filt(s, lo=110, hi=2600) / (3 * len(notes)) * e
    add(s, t0, g, -0.35, 0.6); add(np.roll(s, 600), t0, g, 0.35, 0.6)


def boom(t0, g=1.0):
    """chapter impact: taiko pair + sub drop + brass stab (D minor)"""
    taiko(t0, 0.95 * g, 29); taiko(t0 + 0.012, 0.6 * g, 36, 0.3)
    n = int(2.0 * SR); t = tt(n)
    sb = np.sin(2 * np.pi * np.cumsum(32 + 55 * np.exp(-t * 9)) / SR) * np.exp(-t * 1.7)
    add(sb.astype(np.float32), t0, 0.8 * g, 0, 0.05)
    brass(t0, [38, 45, 50], 0.36 * g)


# ------------------------------------------------------------- arrangement (Dm - Bb - F - C)
PROG = [(38, [62, 65, 69, 74]), (34, [62, 65, 70, 74]), (41, [60, 65, 69, 72]), (36, [60, 64, 67, 72])]
ARP = [0, 2, 1, 3, 2, 1, 3, 2]
FIN = CHAP_BEATS[4] * BEAT

nb = int(np.ceil(END / BAR))
for b in range(nb):
    t0 = b * BAR
    root, ch = PROG[b % 4]
    if t0 >= END - 1e-6: break
    sub(t0, root, 0.32 if t0 < FIN else 0.26, min(BAR, END - t0))
    # 16th synth pulse, filter opens across the piece
    for k in range(16):
        tk = t0 + k * BEAT / 4
        if tk >= END - 2 * BEAT: break
        m = root + 12 + (12 if k % 4 == 2 else 0) + (7 if k % 8 == 7 else 0)
        cut = 600 + 1500 * min(1, tk / FIN) if tk < FIN else 900
        pulse(tk, m, 0.085 if k % 4 == 0 else 0.06, cut)

# drums
for beat in range(0, 34):
    tb = beat * BEAT
    if tb >= END - 2 * BEAT: break
    pos = beat % 4
    half = tb >= FIN  # finished section: half-time, airy
    if beat < 4:  # intro: taiko pulse only
        if pos in (0, 2): taiko(tb, 0.55, 31)
        shaker(tb + BEAT / 2, 0.035)
        continue
    if not half:
        if pos == 0: taiko(tb, 0.75, 31)
        if pos == 1: anvil(tb, 0.22)
        if pos == 2: taiko(tb, 0.55, 33, -0.2); taiko(tb + BEAT * 0.75, 0.4, 36, 0.25)
        if pos == 3: anvil(tb, 0.24, -0.1)
        for k in range(4): shaker(tb + k * BEAT / 4, 0.05 if k % 2 else 0.035)
    else:
        if pos == 0: taiko(tb, 0.6, 31)
        if pos == 2: anvil(tb, 0.16)
        shaker(tb + BEAT / 2, 0.03)
# taiko roll into the logo (accelerating, no riser)
roll = [0, 0.5, 1.0, 1.375, 1.625, 1.75, 1.875]
for k, o in enumerate(roll):
    taiko(END - 2 * BEAT + o * BEAT, 0.35 + 0.07 * k, 33 - (k % 2) * 2, (-0.3, 0.3)[k % 2])

# strings: from GROOVING, then swell for FINISHED
strings(CHAP_BEATS[2] * BEAT, [50, 57, 62, 65], FIN - CHAP_BEATS[2] * BEAT, 0.13, 1.5)
strings(FIN, [50, 57, 62, 65, 69, 74], END - FIN, 0.26, 0.9)
# FINISHED melody on bells
for off, m in [(0, 81), (1, 79), (1.5, 77), (2, 76), (3, 74), (4, 77), (5.5, 76)]:
    bell(FIN + off * BEAT, m, 0.08, 0.25)

# every cut lands on a marimba note; chapter starts get the boom
for cb in CUT_BEATS:
    root, ch = PROG[int(cb * BEAT // BAR + 1e-6) % 4]
    if cb in CHAP_BEATS:
        boom(cb * BEAT, 0.65 if cb == 0 else 0.9)
    marimba(cb * BEAT, ch[ARP[cb % 8] % 4] + 12, 0.15, (-0.35, 0.35)[cb % 2])
    marimba(cb * BEAT + BEAT / 2, ch[(ARP[cb % 8] + 2) % 4] + 12, 0.08, (0.35, -0.35)[cb % 2])

# logo: big boom, Dm(add9), bell arpeggio rides the slat flip, last bell on the glint
boom(END, 1.15)
strings(END, [38, 50, 57, 62, 64, 65], DUR - END, 0.3, 0.25)
for k, m in enumerate([62, 65, 69, 74, 76, 77, 81, 86]):
    bell(END + 0.55 + k * 0.09, m, 0.075, -0.6 + k * 0.17)
bell(END + 2.35, 88, 0.07)
marimba(END + 2.35, 74, 0.08)


# ------------------------------------------------------------- mix
def reverb(x, sec=2.6, seed=0):
    r = np.random.default_rng(seed); n = int(sec * SR); t = tt(n)
    ir = filt(r.normal(0, 1, n).astype(np.float32) * np.exp(-t * 6.9 / sec), lo=200, hi=6000)
    ir[:int(0.018 * SR)] = 0
    m = len(x) + n
    return (np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)] / np.sqrt((ir ** 2).sum())).astype(np.float32)


# sidechain: music ducks under each taiko on the beat
duck = np.ones(N, np.float32)
for beat in range(0, 42):
    i = int(beat * BEAT * SR); n = int(0.25 * SR)
    if i >= N: break
    seg = 1 - 0.35 * np.exp(-np.arange(min(n, N - i)) / (0.07 * SR))
    duck[i:i + len(seg)] = np.minimum(duck[i:i + len(seg)], seg)
drums = np.stack([np.tanh(c * 1.3) for c in DRUM])
mix = DRY * duck + drums + np.stack([reverb(REV[0], seed=1), reverb(REV[1], seed=2)]) * 0.28
mix = np.stack([filt(c, lo=28, hi=16000) for c in mix])
mix /= np.abs(mix).max() + 1e-9
mix = np.tanh(mix * 1.5) / np.tanh(1.5)
fade = np.ones(N, np.float32); nf = int(0.6 * SR); fade[-nf:] = np.linspace(1, 0, nf) ** 2
fade[:int(0.01 * SR)] = np.linspace(0, 1, int(0.01 * SR))
mix = mix * fade / np.abs(mix).max() * 0.89
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype(np.int16).tobytes())
print("wrote", sys.argv[1], f"{DUR:.3f}s")
