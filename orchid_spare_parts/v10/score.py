#!/usr/bin/env python3
"""Original score for Orchid spot #9 "Three Holes": 122 BPM, D major, pizzicato / hybrid pop-orchestral.
Plucked pizzicato ostinato, staccato low strings, celesta line, punchy hybrid drums with finger
snaps, horn-and-timpani hits on the process words, legato strings for FINISHED, and three timpani
strokes that land on the three holes drilling the logo open. No whooshes or risers.
usage: score.py OUT.wav"""
import sys, wave
import numpy as np

SR = 48000
BEAT = 60 / 122
BAR = 4 * BEAT
CUT_BEATS = [0, 6, 12, 14, 18, 21, 27, 33, 35, 39, 47, 49, 52, 58]
CHAP_BEATS = [6, 12, 21, 35, 52]  # CAD DESIGN, CNC SETUP, CNC MILLING, CONTOURING, FINISHED
END = 64 * BEAT
DUR = 72 * BEAT
N = int(SR * DUR)
rng = np.random.default_rng(122)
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


def saw(f, n, harm=30, det=0.0, vib=0.0):
    t = tt(n); f = f * 2 ** (det / 1200); o = np.zeros(n, np.float32); ph = rng.uniform(0, 6)
    fm = f * (1 + vib * np.sin(2 * np.pi * 5.5 * t) * np.minimum(1, t / 0.5))
    phase = 2 * np.pi * np.cumsum(fm) / SR
    for h in range(1, harm + 1):
        if f * h > 15000: break
        o += np.sin(h * phase + ph * h) / h
    return o * 0.6


# ------------------------------------------------------------- instruments
def pizz(t0, m, g=0.16, pan=0.0):
    """pizzicato string: bright attack, partials decaying faster the higher they are, body resonance"""
    n = int(0.9 * SR); t = tt(n); f = hz(m) * (1 + 0.002 * rng.normal()); s = np.zeros(n, np.float32)
    for h in range(1, 12):
        if f * h > 12000: break
        s += np.sin(2 * np.pi * f * h * t + rng.uniform(0, 6)) * np.exp(-t * (5 + 3.5 * h)) / h ** 0.9
    s *= np.minimum(1, t / 0.0015)
    s = s + filt(s, lo=250, hi=900) * 0.6  # wooden body
    add(s * 0.6, t0, g, pan, 0.4)


def stacc(t0, m, g=0.1, pan=0.0):
    n = int(0.16 * SR); t = tt(n)
    s = saw(hz(m), n, 24, -6) + saw(hz(m), n, 24, 6)
    s = filt(s, lo=60, hi=2200) * np.minimum(1, t / 0.008) * np.exp(-t * 18)
    add(s, t0, g, pan, 0.3)


def celesta(t0, m, g=0.09, pan=0.2):
    n = int(1.8 * SR); t = tt(n); f = hz(m)
    s = (np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * f * 4 * t) * np.exp(-t * 9)
         + 0.15 * np.sin(2 * np.pi * f * 6.8 * t) * np.exp(-t * 15)) * np.exp(-t * 2.4)
    add((s * np.minimum(1, t / 0.001)).astype(np.float32), t0, g, pan, 0.6)


def legato(t0, notes, dur, g=0.2, att=0.6):
    n = int(dur * SR); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-8, 0, 8): s += saw(hz(m), n, 18, d, 0.004)
    t = tt(n); e = np.minimum(1, t / att) * np.minimum(1, (dur - t) / 0.4)
    s = filt(s, lo=120, hi=3000) / (3 * len(notes)) * e
    add(s, t0, g, -0.4, 0.55); add(np.roll(s, 700), t0, g, 0.4, 0.55)


def horn(t0, notes, g=0.3, dur=1.2):
    n = int(dur * SR); t = tt(n); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-6, 6): s += saw(hz(m), n, 14, d)
    s = filt(s / (2 * len(notes)), lo=90, hi=1500)
    env = np.minimum(1, t / 0.035) * np.exp(-t * 1.8) * np.minimum(1, (dur - t) / 0.1)
    add(np.tanh(s * env * 2.5) * 0.6, t0, g, 0, 0.5)


def timpani(t0, m=38, g=0.5, dur=1.8, pan=0.0):
    n = int(dur * SR); t = tt(n); f = hz(m)
    s = (np.sin(2 * np.pi * f * t) + 0.5 * np.sin(2 * np.pi * f * 1.5 * t) + 0.3 * np.sin(2 * np.pi * f * 1.99 * t)) * np.exp(-t * 2.6)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=60, hi=700) * np.exp(-t * 45) * 0.4
    add(s.astype(np.float32), t0, g, pan, 0.45)


def kick(t0, g=0.85):
    n = int(0.4 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(50 + 100 * np.exp(-t * 35)) / SR) * np.exp(-t * 7)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=1500, hi=6000) * np.exp(-t * 180) * 0.25
    add(np.tanh(s * 1.6), t0, g, 0, 0.0, bus="drum")


def snap(t0, g=0.25):
    n = int(0.2 * SR); t = tt(n)
    s = filt(rng.normal(0, 1, n).astype(np.float32), lo=1200, hi=7500) * np.exp(-t * 45)
    s += np.sin(2 * np.pi * 1800 * t) * np.exp(-t * 90) * 0.3
    add(s.astype(np.float32), t0, g, -0.1, 0.35, bus="drum")


def shaker(t0, g=0.04):
    n = int(0.07 * SR); t = tt(n)
    e = np.minimum(1, t / 0.015) * np.exp(-t * 50)
    add(filt(rng.normal(0, 1, n).astype(np.float32), lo=5500, hi=12000) * e, t0, g, rng.uniform(-0.4, 0.4), 0.05, bus="drum")


def sub(t0, m, dur, g=0.3):
    n = int(dur * SR); t = tt(n)
    s = np.sin(2 * np.pi * hz(m) * t) * np.minimum(1, t / 0.01) * np.minimum(1, (dur - t) / 0.05)
    add(s.astype(np.float32), t0, g, 0, 0.0)


def hit(t0, g=1.0, chord=(50, 57, 62, 66)):
    n = int(1.6 * SR); t = tt(n)
    sb = np.sin(2 * np.pi * np.cumsum(32 + 60 * np.exp(-t * 10)) / SR) * np.exp(-t * 2)
    add(np.tanh(sb * 1.3).astype(np.float32), t0, 0.75 * g, 0, 0.05)
    kick(t0, 0.85 * g); timpani(t0, 38, 0.5 * g)
    horn(t0, list(chord), 0.34 * g)


# ------------------------------------------------------------- arrangement (D - A - Bm - G)
PROG = [(38, [62, 66, 69, 74]), (33, [61, 64, 69, 73]), (35, [62, 66, 71, 74]), (31, [62, 67, 71, 74])]
PIZZ = [0, 2, 1, 3, 2, 1, 3, 2]
MILL = CHAP_BEATS[2] * BEAT
FIN = CHAP_BEATS[4] * BEAT

nb = int(np.ceil(END / BAR))
for b in range(nb):
    t0 = b * BAR
    root, ch = PROG[b % 4]
    if t0 >= 2 * BEAT:
        sub(t0, root - 12 if root > 36 else root, min(BAR, END - t0), 0.26 if t0 < FIN else 0.2)
    for k in range(8):
        tk = t0 + k * BEAT / 2
        if tk >= END - 1.5 * BEAT: break
        m = ch[PIZZ[k] % 4] - (12 if k % 4 == 0 else 0)
        pizz(tk, m, 0.14 if k % 2 == 0 else 0.1, (-0.4, 0.4)[k % 2])
    if t0 >= MILL:  # staccato low strings in 16ths (skip the downbeat 16th)
        for k in range(16):
            tk = t0 + k * BEAT / 4
            if tk >= END - 1.5 * BEAT or k % 4 == 0: continue
            stacc(tk, root - 12 + (12 if k % 4 == 2 else 0), 0.07 if t0 < FIN else 0.05, (-0.2, 0.2)[k % 2])

# drums: shaker from the start, kick/snap from CAD DESIGN, fuller from CNC MILLING, lighter on FINISHED
for beat in range(0, 64):
    tb = beat * BEAT
    if tb >= END - 2 * BEAT: break
    pos = beat % 4
    shaker(tb + BEAT / 2, 0.03)
    if beat < 6: continue
    fin = tb >= FIN
    if pos == 0 or (pos == 2 and tb >= MILL and not fin): kick(tb, 0.8)
    if pos == 2 and tb >= MILL and not fin: kick(tb + BEAT * 0.5, 0.45)
    if pos in (1, 3): snap(tb, 0.24 if not fin else 0.18)
    if tb >= MILL and not fin:
        for k in (1, 3): shaker(tb + k * BEAT / 4, 0.035)
# timpani lead-in to the logo
for k, o in enumerate([0, 1, 1.5, 2, 2.5, 3, 3.25, 3.5, 3.75]):
    timpani(END - 4 * BEAT + o * BEAT, 38 if k % 2 == 0 else 33, 0.18 + 0.03 * k, 1.0, (-0.3, 0.3)[k % 2])

# celesta line from CNC MILLING; legato strings for FINISHED
MEL = [(0, 78), (0.5, 76), (1, 74), (2, 73), (3, 74), (3.5, 76), (4, 78), (5, 81), (6, 78), (7, 76)]
for rep in range(2):
    for off, m in MEL:
        celesta(MILL + (rep * 8 + off) * BEAT, m, 0.07)
legato(FIN, [50, 57, 62, 66, 69], END - FIN, 0.22, 0.7)
for off, m in [(0, 81), (1, 78), (2, 76), (3, 74), (4, 78), (5, 76), (6, 74), (7, 73), (8, 74)]:
    celesta(FIN + off * BEAT * 0.75, m, 0.075, -0.2)

# cuts land on a pizzicato/celesta accent; process words get the horn hit
for cb in CUT_BEATS:
    root, ch = PROG[int(cb * BEAT // BAR + 1e-6) % 4]
    if cb in CHAP_BEATS:
        hit(cb * BEAT, 0.9, (root - 12 if root > 36 else root, ch[0] - 12, ch[1] - 12, ch[2] - 12))
    else:
        celesta(cb * BEAT, ch[-1] + 12, 0.07, -0.3); pizz(cb * BEAT, ch[0] - 24, 0.2)

# logo: three timpani strokes on the three drill holes, D(add9) chord, celesta on the dots and the glint
hit(END, 1.1, (38, 50, 57, 62))
for j in range(3):
    timpani(END + 0.5 + j * 0.165, (38, 45, 50)[j], 0.4, 1.6, (-0.4, 0, 0.4)[j])
legato(END, [38, 50, 57, 62, 64, 66], DUR - END, 0.26, 0.3)
for j in range(3):
    celesta(END + 1.8 + j * BEAT / 2, (74, 78, 81)[j], 0.09, (-0.3, 0, 0.3)[j])
celesta(END + 2.3, 86, 0.08)


# ------------------------------------------------------------- mix
def reverb(x, sec=2.4, seed=0):
    r = np.random.default_rng(seed); n = int(sec * SR); t = tt(n)
    ir = filt(r.normal(0, 1, n).astype(np.float32) * np.exp(-t * 6.9 / sec), lo=200, hi=6500)
    ir[:int(0.015 * SR)] = 0
    m = len(x) + n
    return (np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)] / np.sqrt((ir ** 2).sum())).astype(np.float32)


drums = np.stack([np.tanh(c * 1.2) for c in DRUM])
mix = DRY + drums + np.stack([reverb(REV[0], seed=1), reverb(REV[1], seed=2)]) * 0.27
mix = np.stack([filt(c, lo=28, hi=16500) for c in mix])
mix /= np.abs(mix).max() + 1e-9
mix = np.tanh(mix * 1.5) / np.tanh(1.5)
fade = np.ones(N, np.float32); nf = int(0.6 * SR); fade[-nf:] = np.linspace(1, 0, nf) ** 2
fade[:int(0.01 * SR)] = np.linspace(0, 1, int(0.01 * SR))
mix = mix * fade / np.abs(mix).max() * 0.89
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype(np.int16).tobytes())
print("wrote", sys.argv[1], f"{DUR:.3f}s")
