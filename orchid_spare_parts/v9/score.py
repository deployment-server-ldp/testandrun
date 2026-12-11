#!/usr/bin/env python3
"""Original score for Orchid spot #8 "Index": 100 BPM, E minor, cinematic synthwave drive.
Driving 8th-note saw bass, lush chorused pads, 16th arp, gated-reverb snare, electronic toms,
saw-brass stabs on the process words, a lead hook for DETAILING, and three plucked notes that
land on the logo's three indexing steps. No whooshes or risers.
usage: score.py OUT.wav"""
import sys, wave
import numpy as np

SR = 48000
BEAT = 60 / 100
BAR = 4 * BEAT
CUT_BEATS = [0, 4, 7, 11, 14, 18, 22, 26, 30, 33, 37]
CHAP_BEATS = [0, 7, 18, 26, 33]  # CAD DESIGN, ROUGHING, SLOTTING, DETAILING, FINISHED
END = 40 * BEAT
DUR = 48 * BEAT
N = int(SR * DUR)
rng = np.random.default_rng(100)
DRY = np.zeros((2, N), np.float32); DRUM = np.zeros((2, N), np.float32); REV = np.zeros((2, N), np.float32)
GREV = np.zeros((2, N), np.float32)  # gated-reverb send (snare)


def hz(m): return 440.0 * 2 ** ((m - 69) / 12)
def tt(n): return np.arange(n, dtype=np.float32) / SR


def add(sig, t0, g=1.0, pan=0.0, rev=0.2, bus=None, gate=0.0):
    i = int(round(t0 * SR))
    if i >= N or i < 0: return
    sig = sig[:N - i] * g
    lr = (np.sqrt(0.5 * (1 - pan)), np.sqrt(0.5 * (1 + pan)))
    b = DRUM if bus == "drum" else DRY
    for c in range(2):
        b[c, i:i + len(sig)] += sig * lr[c]
        REV[c, i:i + len(sig)] += sig * lr[c] * rev
        if gate: GREV[c, i:i + len(sig)] += sig * lr[c] * gate


def filt(x, lo=None, hi=None):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR); m = np.ones_like(f)
    if hi: m /= np.sqrt(1 + (f / hi) ** 4)
    if lo: m /= np.sqrt(1 + (lo / np.maximum(f, 1e-3)) ** 4)
    return np.fft.irfft(X * m, len(x)).astype(np.float32)


def saw(f, n, harm=30, det=0.0, vib=0.0):
    t = tt(n); f = f * 2 ** (det / 1200); o = np.zeros(n, np.float32); ph = rng.uniform(0, 6)
    fm = f * (1 + vib * np.sin(2 * np.pi * 5.2 * t) * np.minimum(1, t / 0.4))
    phase = 2 * np.pi * np.cumsum(fm) / SR
    for h in range(1, harm + 1):
        if f * h > 15000: break
        o += np.sin(h * phase + ph * h) / h
    return o * 0.6


def onepole(x, cutoff):
    """time-varying one-pole low-pass, cutoff array in Hz"""
    a = np.exp(-2 * np.pi * np.asarray(cutoff, np.float32) / SR) * np.ones(len(x), np.float32)
    y = np.zeros_like(x); s = 0.0
    for i in range(len(x)):
        s = a[i] * s + (1 - a[i]) * x[i]; y[i] = s
    return y


# ------------------------------------------------------------- instruments
def kick(t0, g=0.9):
    n = int(0.45 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(46 + 120 * np.exp(-t * 30)) / SR) * np.exp(-t * 6)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=1200, hi=5000) * np.exp(-t * 150) * 0.2
    add(np.tanh(s * 1.7), t0, g, 0, 0.0, bus="drum")


def snare(t0, g=0.5):
    n = int(0.3 * SR); t = tt(n)
    s = filt(rng.normal(0, 1, n).astype(np.float32), lo=300, hi=8000) * np.exp(-t * 16)
    s += np.sin(2 * np.pi * np.cumsum(220 * (1 + 0.3 * np.exp(-t * 40))) / SR) * np.exp(-t * 25) * 0.6
    add(s.astype(np.float32), t0, g, 0, 0.0, bus="drum", gate=1.0)


def hat(t0, g=0.04):
    n = int(0.05 * SR); t = tt(n)
    add(filt(rng.normal(0, 1, n).astype(np.float32), lo=7500, hi=14000) * np.exp(-t * 90), t0, g, rng.uniform(-0.3, 0.3), 0.04, bus="drum")


def etom(t0, m, g=0.35, pan=0.0):
    n = int(0.5 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(hz(m) * (1 + 0.8 * np.exp(-t * 14))) / SR) * np.exp(-t * 6)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=200, hi=3000) * np.exp(-t * 40) * 0.2
    add(s.astype(np.float32), t0, g, pan, 0.2, bus="drum", gate=0.5)


def bass8(t0, m, g=0.3, dur=None):
    dur = dur or BEAT / 2 * 0.92
    n = int(dur * SR); t = tt(n)
    s = saw(hz(m), n, 24, -5) + saw(hz(m), n, 24, 5)
    s = onepole(s, 300 + 1700 * np.exp(-t * 18)) * np.minimum(1, t / 0.003) * np.minimum(1, (dur - t) / 0.01)
    add(s * 1.4, t0, g, 0, 0.02)


def pad(t0, notes, dur, g=0.12, att=0.5):
    n = int(dur * SR); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-14, -5, 5, 14): s += saw(hz(m), n, 16, d)
    t = tt(n); e = np.minimum(1, t / att) * np.minimum(1, (dur - t) / 0.3)
    s = filt(s, lo=140, hi=3000) / (4 * len(notes)) * e
    add(s, t0, g, -0.5, 0.45); add(np.roll(s, 900), t0, g, 0.5, 0.45)


def arp(t0, m, g=0.05, cut=2500, pan=0.0):
    n = int(0.22 * SR); t = tt(n)
    ph = 2 * np.pi * hz(m) * t
    s = np.sign(np.sin(ph)) * 0.5 + 0.5 * np.sin(ph)  # square-ish
    s = filt(s.astype(np.float32), hi=cut) * np.exp(-t * 16) * np.minimum(1, t / 0.002)
    add(s, t0, g, pan, 0.35)


def lead(t0, m, dur, g=0.09, pan=0.15):
    n = int(dur * SR); t = tt(n)
    s = saw(hz(m), n, 30, -6, 0.006) + saw(hz(m), n, 30, 6, 0.006)
    s = filt(s, hi=3800) * np.minimum(1, t / 0.02) * np.minimum(1, (dur - t) / 0.08) * (0.8 + 0.2 * np.exp(-t * 3))
    add(s, t0, g, pan, 0.5)


def brass(t0, notes, g=0.3, dur=1.4):
    n = int(dur * SR); t = tt(n); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-10, 0, 10): s += saw(hz(m), n, 30, d)
    s /= 3 * len(notes)
    y = onepole(s, 400 + 3000 * np.exp(-t * 5))
    add(np.tanh(y * np.minimum(1, t / 0.015) * np.exp(-t * 2) * 3) * 0.5, t0, g, 0, 0.4)


def bell(t0, m, g=0.1, pan=0.0):
    n = int(2.2 * SR); t = tt(n); f = hz(m)
    s = np.sin(2 * np.pi * f * t + 1.4 * np.exp(-t * 3) * np.sin(2 * np.pi * f * 3.5 * t)) * np.exp(-t * 2)
    add(s.astype(np.float32), t0, g, pan, 0.55)


def impact(t0, g=1.0, chord=(40, 47, 52, 55)):
    n = int(1.8 * SR); t = tt(n)
    sb = np.sin(2 * np.pi * np.cumsum(30 + 70 * np.exp(-t * 10)) / SR) * np.exp(-t * 1.8)
    add(np.tanh(sb * 1.3).astype(np.float32), t0, 0.8 * g, 0, 0.05)
    kick(t0, 0.9 * g); snare(t0, 0.55 * g); etom(t0, 38, 0.4 * g)
    brass(t0, list(chord), 0.32 * g)


# ------------------------------------------------------------- arrangement (Em - C - G - D)
PROG = [(40, [52, 55, 59, 64]), (36, [52, 55, 60, 64]), (43, [50, 55, 59, 62]), (38, [50, 54, 57, 62])]
ARPN = [0, 1, 2, 3, 2, 1, 2, 3]
FIN = CHAP_BEATS[4] * BEAT
ROUGH = CHAP_BEATS[1] * BEAT

nb = int(np.ceil(END / BAR))
for b in range(nb):
    t0 = b * BAR
    root, ch = PROG[b % 4]
    pad(t0, ch, min(BAR + 0.15, END - t0 + 0.05), 0.11 if t0 < FIN else 0.16)
    for k in range(8):
        tk = t0 + k * BEAT / 2
        if tk >= END - 1.5 * BEAT: break
        if tk >= ROUGH * 0.55:
            bass8(tk, root - 12 + (12 if k % 2 else 0) * (tk >= ROUGH), 0.3 if tk < FIN else 0.22)
    for k in range(16):
        tk = t0 + k * BEAT / 4
        if tk >= END - 1.5 * BEAT or tk < ROUGH: continue
        cut = 1500 + 3500 * min(1, (tk - ROUGH) / (FIN - ROUGH))
        arp(tk, ch[ARPN[k % 8]] + 12, 0.045 if k % 4 == 0 else 0.03, cut, (-0.35, 0.35)[k % 2])
if True:  # intro bass: long notes
    for b in range(2):
        root, _ = PROG[b % 4]
        bass8(b * BAR, root - 12, 0.22, BAR * 0.9)

# drums
for beat in range(0, 40):
    tb = beat * BEAT
    if tb >= END - 2 * BEAT: break
    pos = beat % 4
    fin = tb >= FIN
    if beat < 4:
        hat(tb + BEAT / 2, 0.03); continue
    if pos in (0, 2) or (pos == 3 and beat >= 18 and not fin): kick(tb if pos != 3 else tb + BEAT / 2, 0.85 if pos != 3 else 0.5)
    if pos in (1, 3) and beat >= 7: snare(tb, 0.3 if not fin else 0.24)
    if beat >= 7 and not fin:
        for k in range(4): hat(tb + k * BEAT / 4, 0.05 if k % 2 else 0.03)
    elif fin:
        hat(tb + BEAT / 2, 0.035)
# electronic tom fills into the chapters and into the logo
for cb in CHAP_BEATS[1:]:
    for k, m in enumerate([50, 47, 43, 40]):
        etom(cb * BEAT - BEAT + k * BEAT / 4, m, 0.22 + 0.03 * k, (-0.4, -0.15, 0.15, 0.4)[k])
for k, m in enumerate([52, 50, 47, 45, 43, 40, 38, 36]):
    etom(END - 2 * BEAT + k * BEAT / 4, m, 0.22 + 0.03 * k, -0.5 + k * 0.14)

# lead hook for DETAILING
HOOK = [(0, 71, 1.0), (1, 74, 0.5), (1.5, 76, 1.5), (3, 74, 0.5), (3.5, 71, 0.5), (4, 67, 1.5), (5.5, 69, 0.5), (6, 71, 2.0)]
for off, m, du in HOOK:
    lead(CHAP_BEATS[3] * BEAT + off * BEAT, m, du * BEAT, 0.085)

# every cut lands on a pluck; process words get the impact
for cb in CUT_BEATS:
    root, ch = PROG[int(cb * BEAT // BAR + 1e-6) % 4]
    if cb in CHAP_BEATS:
        impact(cb * BEAT, 0.6 if cb == 0 else 0.9, (root - 12, root - 5, root, root + 3 if root in (40,) else root + 4))
    else:
        arp(cb * BEAT, ch[-1] + 12, 0.08, 4000, -0.2); bell(cb * BEAT, ch[-1] + 12, 0.05)

# logo: impact, Em(add9) pad, three plucks on ORCHID's three index steps, note on the bar, bell on the glint
impact(END, 1.15, (28, 40, 47, 52))
pad(END, [40, 52, 55, 59, 64, 66], DUR - END, 0.22, 0.2)
for k, m in enumerate([64, 67, 71]):
    tk = END + 0.55 + k * 0.55 / 3
    arp(tk, m + 12, 0.11, 5000, (-0.3, 0, 0.3)[k]); bell(tk, m + 12, 0.06)
bell(END + 1.0, 74, 0.07, 0.3)
bell(END + 1.45, 76, 0.08, -0.2); arp(END + 1.45, 64, 0.08, 3000)
bell(END + 2.4, 83, 0.07)


# ------------------------------------------------------------- mix
def reverb(x, sec=2.4, seed=0, gated=False):
    r = np.random.default_rng(seed); n = int(sec * SR); t = tt(n)
    env = np.exp(-t * 6.9 / sec)
    if gated:  # 80s gated room: flat, then cut
        env = np.where(t < 0.28, 1.0, np.exp(-(t - 0.28) * 120)).astype(np.float32)
    ir = filt(r.normal(0, 1, n).astype(np.float32) * env, lo=250, hi=7000)
    ir[:int(0.01 * SR)] = 0
    m = len(x) + n
    return (np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)] / np.sqrt((ir ** 2).sum())).astype(np.float32)


duck = np.ones(N, np.float32)
for beat in range(4, 40, 2):
    i = int(beat * BEAT * SR); n = int(BEAT * SR)
    seg = 1 - 0.3 * np.exp(-np.arange(min(n, N - i)) / (0.08 * SR))
    duck[i:i + len(seg)] = np.minimum(duck[i:i + len(seg)], seg)
drums = np.stack([np.tanh(c * 1.25) for c in DRUM])
mix = (DRY * duck + drums + np.stack([reverb(REV[0], seed=1), reverb(REV[1], seed=2)]) * 0.26
       + np.stack([reverb(GREV[0], 0.5, 3, True), reverb(GREV[1], 0.5, 4, True)]) * 0.22)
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
