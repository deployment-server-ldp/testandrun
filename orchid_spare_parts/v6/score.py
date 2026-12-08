#!/usr/bin/env python3
"""Original score for Orchid spot #5 "Noir Rouge": 88 BPM, C minor, cinematic noir trip-hop.
Rhodes chords, plucked upright bass, dusty swung drums, vibraphone line, string swells,
orchestral chapter hits. No whooshes or risers: cuts land on drums/notes.
usage: score.py OUT.wav"""
import sys, wave
import numpy as np

SR = 48000
BEAT = 60 / 88
BAR = 4 * BEAT
CUT_BEATS = [0, 4, 6, 9, 12, 14, 16, 19, 22, 26, 29]
CHAP_BEATS = [6, 16, 22]  # chapter-word starts (CNC MILLING, TOOTH PROFILE, FINISHED)
END = 32 * BEAT
DUR = 39 * BEAT
N = int(SR * DUR)
rng = np.random.default_rng(88)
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


def filt(x, lo=None, hi=None, bp=None):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR); m = np.ones_like(f)
    if hi: m /= np.sqrt(1 + (f / hi) ** 4)
    if lo: m /= np.sqrt(1 + (lo / np.maximum(f, 1e-3)) ** 4)
    if bp:
        m *= sum(g / (1 + ((f - fc) / bw) ** 2) for fc, bw, g in bp)
    return np.fft.irfft(X * m, len(x)).astype(np.float32)


def saw(f, n, harm=20, det=0.0):
    t = tt(n); f = f * 2 ** (det / 1200); o = np.zeros(n, np.float32); ph = rng.uniform(0, 6)
    for h in range(1, harm + 1):
        if f * h > 14000: break
        o += np.sin(2 * np.pi * f * h * t + ph * h) / h
    return o * 0.6


# ------------------------------------------------------------- instruments
def rhodes(t0, m, g=0.18, dur=2.6, pan=0.0):
    n = int(dur * SR); t = tt(n); f = hz(m)
    mod = 1.8 * np.exp(-t * 9)
    s = np.sin(2 * np.pi * f * t + mod * np.sin(2 * np.pi * f * 14 * t) * 0.15 + mod * 0.4 * np.sin(2 * np.pi * f * t))
    s *= np.exp(-t * 1.1) * (1 + 0.12 * np.sin(2 * np.pi * 4.5 * t)) * np.minimum(1, t * 500)
    add(s.astype(np.float32), t0, g, pan, 0.35)


def chord(t0, notes, g=0.16, dur=2.6):
    for k, m in enumerate(notes):
        rhodes(t0 + k * 0.012, m, g, dur, -0.4 + 0.8 * k / max(len(notes) - 1, 1))


def ubass(t0, m, g=0.5, dur=None):
    dur = dur or BEAT * 0.9
    n = int(dur * SR); t = tt(n); f = hz(m) * (1 + 0.02 * np.exp(-t * 30))
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = (np.sin(ph) + 0.45 * np.sin(2 * ph) + 0.15 * np.sin(3 * ph)) * np.exp(-t * 3.2)
    s *= np.minimum(1, t / 0.003) * np.minimum(1, (dur - t) / 0.03)
    add(filt(s.astype(np.float32), hi=1200), t0, g, 0.05, 0.08)


def kick(t0, g=1.0):
    n = int(0.45 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(50 + 90 * np.exp(-t * 32)) / SR) * np.exp(-t * 6.5)
    s += filt(rng.normal(0, 1, n).astype(np.float32), hi=900) * np.exp(-t * 60) * 0.25
    add(np.tanh(s * 1.8), t0, g, 0, 0.04, bus="drum")


def snare(t0, g=0.5):
    n = int(0.45 * SR); t = tt(n)
    s = filt(rng.normal(0, 1, n).astype(np.float32), lo=220, hi=6000) * np.exp(-t * 14)
    s += np.sin(2 * np.pi * 185 * t) * np.exp(-t * 25) * 0.7
    add(s.astype(np.float32), t0, g, 0.05, 0.35, bus="drum")


def hat(t0, g=0.1):
    n = int(0.07 * SR); t = tt(n)
    s = filt(rng.normal(0, 1, n).astype(np.float32), lo=6000, hi=11000) * np.exp(-t * 70)
    add(s, t0, g, rng.uniform(-0.3, 0.3), 0.05, bus="drum")


def rim(t0, g=0.18):
    n = int(0.06 * SR); t = tt(n)
    s = (np.sin(2 * np.pi * 1650 * t) + filt(rng.normal(0, 1, n).astype(np.float32), lo=2000) * 0.5) * np.exp(-t * 110)
    add(s.astype(np.float32), t0, g, -0.25, 0.3, bus="drum")


def tom(t0, m, g=0.35):
    n = int(0.6 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(hz(m) * (1 + 0.35 * np.exp(-t * 25))) / SR) * np.exp(-t * 7)
    add(s.astype(np.float32), t0, g, rng.uniform(-0.3, 0.3), 0.3, bus="drum")


def vibe(t0, m, g=0.16, pan=0.2):
    n = int(2.2 * SR); t = tt(n); f = hz(m)
    s = (np.sin(2 * np.pi * f * t) + 0.25 * np.sin(2 * np.pi * f * 4 * t) * np.exp(-t * 8)) * np.exp(-t * 1.6)
    s *= (1 + 0.3 * np.sin(2 * np.pi * 5.5 * t)) * np.minimum(1, t * 900)
    add(s.astype(np.float32), t0, g, pan, 0.55)


def strings(t0, notes, dur, g=0.25, att=0.8):
    n = int(dur * SR); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-7, 0, 7): s += saw(hz(m), n, 16, d)
    t = tt(n); e = np.minimum(1, t / att) * np.minimum(1, (dur - t) / 0.5)
    s = filt(s, lo=90, hi=2200) / (3 * len(notes)) * e
    add(s, t0, g, -0.3, 0.6); add(np.roll(s, 500), t0, g, 0.3, 0.6)


def timpani(t0, m=36, g=0.6, dur=2.0):
    n = int(dur * SR); t = tt(n); f = hz(m)
    s = (np.sin(2 * np.pi * f * t) + 0.5 * np.sin(2 * np.pi * f * 1.5 * t) + 0.3 * np.sin(2 * np.pi * f * 2 * t)) * np.exp(-t * 2.2)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=60, hi=500) * np.exp(-t * 40) * 0.4
    add(s.astype(np.float32), t0, g, 0, 0.4)


def hit(t0, g=1.0):
    """orchestral noir hit: low string stab + timpani + sub + low piano octave"""
    n = int(2.5 * SR); t = tt(n)
    s = np.zeros(n, np.float32)
    for m in (24, 36, 43, 48):
        for d in (-8, 8): s += saw(hz(m), n, 20, d)
    s = filt(s, hi=1800) / 8 * np.minimum(1, t / 0.01) * np.exp(-t * 2.5)
    add(np.tanh(s * 2) * 0.6, t0, g, 0, 0.5)
    sub = np.sin(2 * np.pi * np.cumsum(34 + 60 * np.exp(-t * 10)) / SR) * np.exp(-t * 1.5)
    add(sub.astype(np.float32), t0, g * 0.8, 0, 0.1)
    timpani(t0, 36, 0.5 * g)
    rhodes(t0, 36, 0.35 * g, 3.0); rhodes(t0, 24, 0.3 * g, 3.0)


# ------------------------------------------------------------- arrangement
PROG = [([48, 51, 55, 58, 62], 36), ([44, 48, 51, 55], 32), ([41, 44, 48, 51, 55], 29), ([43, 47, 50, 53, 56], 31)]
BASSLINE = [0, None, 7, 10, 12, None, 7, 3]  # 8th-note slots, relative to root
SW_ = 0.6  # swing ratio


def swing(i8):
    return (i8 // 2) * BEAT + (BEAT * SW_ if i8 % 2 else 0)


nb = int(np.ceil(END / BAR))
for b in range(nb):
    t0 = b * BAR
    notes, root = PROG[b % 4]
    chord(t0, notes, 0.13 if t0 < CHAP_BEATS[0] * BEAT else 0.15, BAR + 0.3)
    if t0 >= CUT_BEATS[1] * BEAT:
        for k, rel in enumerate(BASSLINE):
            if rel is None: continue
            tb = t0 + swing(k)
            if tb >= END - 2 * BEAT: break
            ubass(tb, root + rel, 0.42)
    else:
        ubass(t0, root, 0.35, BAR * 0.9)

# drums: light from beat 4, full boom-bap from chapter 2, sparse during "FINISHED"
fin = CHAP_BEATS[2] * BEAT
for beat in range(4, 32):
    tb = beat * BEAT
    if tb >= END - 2 * BEAT: break
    full = beat >= CHAP_BEATS[0] and not (fin <= tb)
    pos = beat % 4
    if full:
        if pos == 0: kick(tb, 0.95)
        if pos == 1: snare(tb, 0.5)
        if pos == 2: kick(tb, 0.75); kick(tb + BEAT * SW_, 0.5)
        if pos == 3: snare(tb, 0.55)
        for k in range(2): hat(tb + (BEAT * SW_ if k else 0), 0.09 if k else 0.12)
    else:
        if pos == 0: kick(tb, 0.6 if tb < fin else 0.4)
        rim(tb + BEAT * SW_, 0.12)
        hat(tb, 0.06)
# tonal tom fill into the logo
for k, m in enumerate([48, 46, 43, 41, 39, 36, 36, 34]):
    tom(END - 2 * BEAT + k * BEAT / 4, m, 0.25 + 0.03 * k)

# vibraphone line from chapter 3
MEL = [(0, 67), (1.5, 70), (2, 72), (3, 70), (4, 68), (5.5, 67), (6, 63), (7, 65), (8, 67), (10, 62)]
for off, m in MEL:
    vibe(CHAP_BEATS[1] * BEAT + off * BEAT, m + 12, 0.14)
# strings swell for the product chapter
strings(fin, [55, 60, 63, 67], END - fin, 0.28, 1.2)

# cuts sit on notes; chapter starts get the big hit
for cb in CUT_BEATS[1:]:
    if cb in CHAP_BEATS: continue
    notes, _ = PROG[int(cb * BEAT // BAR) % 4]
    vibe(cb * BEAT, notes[-1] + 12, 0.1, -0.3)
for cb in CHAP_BEATS:
    hit(cb * BEAT, 0.85)
hit(0.0, 0.45)

# logo: big hit, letters fill rides a vibraphone run, final Cm(add9)
hit(END, 1.1)
strings(END, [36, 48, 55, 60, 63, 62], DUR - END, 0.34, 0.3)
chord(END, [48, 51, 55, 62, 67], 0.16, DUR - END)
for k, m in enumerate([72, 74, 75, 79, 82, 84, 86, 87]):
    vibe(END + 1.35 + k * 0.1, m, 0.1, -0.5 + k * 0.13)
vibe(END + 2.5, 91, 0.08)

# vinyl crackle bed (sparse clicks, very low) for the noir texture
cr = np.zeros(N, np.float32)
idx = rng.integers(0, N, int(DUR * 30))
cr[idx] = rng.uniform(-1, 1, len(idx)) * rng.uniform(0.2, 1, len(idx))
cr = filt(cr, lo=1500, hi=8000) * 0.5 + filt(rng.normal(0, 1, N).astype(np.float32), lo=300, hi=4000) * 0.004
DRY += np.stack([cr, np.roll(cr, 300)]) * 0.35


# ------------------------------------------------------------- mix
def reverb(x, sec=2.8, seed=0):
    r = np.random.default_rng(seed); n = int(sec * SR); t = tt(n)
    ir = filt(r.normal(0, 1, n).astype(np.float32) * np.exp(-t * 6.9 / sec), lo=200, hi=5500)
    ir[:int(0.02 * SR)] = 0
    m = len(x) + n
    return (np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)] / np.sqrt((ir ** 2).sum())).astype(np.float32)


drums = np.stack([filt(np.tanh(c * 1.6), hi=9000) for c in DRUM])  # dusty drum bus
mix = DRY + drums + np.stack([reverb(REV[0], seed=1), reverb(REV[1], seed=2)]) * 0.3
mix = np.stack([filt(c, lo=30, hi=15000) for c in mix])
mix /= np.abs(mix).max() + 1e-9
mix = np.tanh(mix * 1.4) / np.tanh(1.4)
fade = np.ones(N, np.float32); nf = int(0.6 * SR); fade[-nf:] = np.linspace(1, 0, nf) ** 2
fade[:int(0.02 * SR)] = np.linspace(0, 1, int(0.02 * SR))
mix = mix * fade / np.abs(mix).max() * 0.89
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype(np.int16).tobytes())
print("wrote", sys.argv[1], f"{DUR:.3f}s")
