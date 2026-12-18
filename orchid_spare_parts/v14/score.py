#!/usr/bin/env python3
"""Original score for Orchid spot #13 "Aperture": 75 BPM, C minor, cinematic boom-bap.
Punchy kick and roomy snare with swung 16th hats, a round upright-style bass with sub,
legato strings, a soft piano riff, short brass stabs on the off-beats, and faint vinyl
texture. Process words get a brass "hit" + timpani boom; other cuts get a muted click.
A two-beat pickup puts every process word on a downbeat. No whooshes or risers.
usage: score.py OUT.wav"""
import sys, wave
import numpy as np

SR = 48000
BEAT = 60 / 75
CUT_BEATS = [0, 3, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 26, 28, 30, 32, 34]
CHAP_BEATS = [0, 6, 14, 26, 34]  # CLAMPING, TOOLING, MILLING, DETAILING, FINISHED
OFF = 2
ENDB = 36
END = ENDB * BEAT
DUR = 44 * BEAT
N = int(SR * DUR)
SWING = 0.12  # late 16ths, as a fraction of a beat
rng = np.random.default_rng(75)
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


def saw(f, n, harm=30, det=0.0, vib=0.0):
    t = tt(n); f = f * 2 ** (det / 1200); o = np.zeros(n, np.float32); ph = rng.uniform(0, 6)
    fm = f * (1 + vib * np.sin(2 * np.pi * 5.2 * t) * np.minimum(1, t / 0.4))
    phase = 2 * np.pi * np.cumsum(fm) / SR
    for h in range(1, harm + 1):
        if f * h > 12000: break
        o += np.sin(h * phase + ph * h) / h
    return o * 0.6


# ------------------------------------------------------------- drums
def kick(t0, g=0.9):
    n = int(0.4 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(46 + 110 * np.exp(-t * 30)) / SR) * np.exp(-t * 7)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=1500, hi=6000) * np.exp(-t * 250) * 0.35
    add(np.tanh(s * 2.0), t0, g, 0, 0.02, bus="drum")


def snare(t0, g=0.5):
    n = int(0.45 * SR); t = tt(n)
    body = np.sin(2 * np.pi * np.cumsum(175 + 50 * np.exp(-t * 50)) / SR) * np.exp(-t * 22)
    nz = filt(rng.normal(0, 1, n).astype(np.float32), lo=900, hi=8000) * np.exp(-t * 13)
    add(np.tanh((body * 0.8 + nz) * 1.5).astype(np.float32), t0, g, 0.05, 0.35, bus="drum")


def hat(t0, g=0.04, pan=0.3):
    n = int(0.05 * SR); t = tt(n)
    add(filt(rng.normal(0, 1, n).astype(np.float32), lo=6500, hi=13000) * np.exp(-t * 90), t0, g, pan, 0.05, bus="drum")


def click(t0, g=0.07, pan=0.0):
    n = int(0.06 * SR); t = tt(n)
    s = (np.sin(2 * np.pi * 1200 * t) * 0.5 + filt(rng.normal(0, 1, n).astype(np.float32), lo=2000, hi=7000)) * np.exp(-t * 110)
    add(s.astype(np.float32), t0, g, pan, 0.25, bus="drum")


def timpani(t0, m=36, g=0.8):
    n = int(2.2 * SR); t = tt(n); f = hz(m)
    s = sum(a * np.sin(2 * np.pi * f * r * t * (1 + 0.04 * np.exp(-t * 12))) * np.exp(-t * d)
            for r, a, d in ((1, 1, 1.6), (1.5, 0.5, 2.5), (1.99, 0.35, 3.0), (2.44, 0.2, 4)))
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=60, hi=900) * np.exp(-t * 25) * 0.6
    add(np.tanh(s * 1.4).astype(np.float32), t0, g, 0, 0.45, bus="drum")


# ------------------------------------------------------------- tonal
def bass(t0, m, dur, g=0.35):
    n = int(dur * SR); t = tt(n); f = hz(m)
    s = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(4 * np.pi * f * t) * np.exp(-t * 6) + 0.15 * np.sin(6 * np.pi * f * t) * np.exp(-t * 9)
    s *= np.minimum(1, t / 0.006) * np.exp(-t * 1.5) * np.minimum(1, (dur - t) / 0.04)
    add(np.tanh(s * 1.3).astype(np.float32), t0, g, 0, 0.02, bus="bass")


def strings(t0, notes, dur, g=0.06, att=0.6):
    n = int(dur * SR); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-8, 0, 8): s += saw(hz(m), n, 26, d, 0.004)
    t = tt(n)
    s = filt(s, lo=180, hi=3200) / (3 * len(notes))
    s *= np.minimum(1, t / att) * np.minimum(1, (dur - t) / 0.5)
    add(s, t0, g, -0.4, 0.55); add(np.roll(s, 600), t0, g, 0.4, 0.55)


def piano(t0, m, g=0.1, dur=1.8, pan=0.0):
    n = int(dur * SR); t = tt(n); f = hz(m); s = np.zeros(n, np.float32)
    for h, a in ((1, 1.0), (2, 0.45), (3, 0.2), (4, 0.1), (5, 0.05)):
        s += a * np.sin(2 * np.pi * f * h * np.sqrt(1 + 0.0004 * h * h) * t) * np.exp(-t * (1.3 + 0.9 * h))
    s *= np.minimum(1, t / 0.003) * np.minimum(1, (dur - t) / 0.08)
    add(filt(s, hi=3800), t0, g, pan, 0.4)


def brass(t0, notes, dur=0.32, g=0.08, pan=0.0):
    n = int(dur * SR); t = tt(n); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-6, 6): s += saw(hz(m), n, 30, d)
    env = np.minimum(1, t / 0.02) * np.exp(-t * 3) * np.minimum(1, (dur - t) / 0.05)
    bright = 700 + 2600 * np.exp(-t * 8)
    # time-varying brightness approximated by blending a dark and a bright filtered copy
    dark = filt(s, hi=900); br = filt(s, hi=3500)
    k = (bright - 700) / 2600
    out = (dark * (1 - k) + br * k) * env / (2 * len(notes))
    add(np.tanh(out * 2.5).astype(np.float32), t0, g, pan, 0.4)


# ------------------------------------------------------------- arrangement: Cm - Ab - Eb - G7 (one bar each)
PROG = [(36, [60, 63, 67]), (32, [60, 63, 68]), (39, [58, 63, 67]), (31, [59, 62, 65, 67])]
TOOL, MILL, DETAIL, FIN = CHAP_BEATS[1:]


def chord_at(b):
    k = int((b - OFF) // 4) if b >= OFF else 0
    return PROG[k % 4]


def sw(b):  # swing: the 2nd and 4th 16th of each beat come late
    frac = round((b % 1) * 4)
    return b + (SWING * 0.25 if frac in (1, 3) else 0)


# strings and bass all the way through
for b0 in range(OFF, ENDB, 4):
    root, ch = chord_at(b0)
    strings(bt(b0), [m - 12 for m in ch[:3]] + [ch[0]], bt(4) + 0.3, 0.05 if b0 < MILL else 0.065)
    if b0 >= TOOL:
        bass(bt(b0), root, bt(1.4), 0.36)
        bass(bt(b0 + 1.75), root, bt(0.6), 0.28)
        bass(bt(b0 + 2.5), root + 7 if root < 36 else root - 5, bt(1.2), 0.3)
strings(0, [48, 55, 60], bt(OFF) + 0.3, 0.04, 0.3)

# piano riff (descending, answered) from the top
riff = [(0, 72), (0.75, 70), (1.5, 67), (2.5, 68), (3.25, 67)]
for b0 in range(OFF - 4, ENDB, 4):
    for off, m in riff:
        tb = b0 + off
        if tb < 0 or tb >= ENDB: continue
        piano(bt(tb), m, 0.09, 1.6, 0.15)

# drums: boom-bap with swung hats from TOOLING, half-time kick + rim before
for b4 in range(0, ENDB * 4):
    b = b4 / 4
    beat = int(b)
    if b < OFF or b >= ENDB - 1: continue
    rel = (b - OFF) % 4
    if beat < TOOL:
        if rel == 0: kick(bt(b), 0.7)
        if rel == 2: click(bt(b), 0.08)
        if b4 % 2 == 0: hat(bt(sw(b)), 0.02)
        continue
    if FIN <= b < FIN + 1: continue                       # breath on FINISHED
    if rel in (0, 1.75, 2.5): kick(bt(b), 0.9 if rel == 0 else 0.7)
    if rel in (1, 3): snare(bt(b), 0.5)
    if rel == 3.75 and beat >= MILL: snare(bt(b), 0.14)  # ghost
    hat(bt(sw(b)), 0.045 if b4 % 2 == 0 else 0.025, (0.3, 0.15)[b4 % 2])
    # brass stabs on the off-beats from MILLING
    if beat >= MILL and rel in (1.5, 3.5) and beat < ENDB - 1:
        root, ch = chord_at(b)
        brass(bt(b), [m - 12 for m in ch[:3]], 0.28, 0.08 if beat < FIN else 0.06, (-0.3, 0.3)[int(rel) % 2])
# last beat before the logo: snare double + kick, no riser
snare(bt(ENDB - 1), 0.45); snare(bt(ENDB - 0.5), 0.5); kick(bt(ENDB - 1), 0.8)

# FINISHED: string melody on top
for off, m, du in [(0, 79, 1.5), (1.5, 77, 0.5), (2, 75, 1), (3, 74, 1), (4, 75, 2)]:
    strings(bt(FIN + off), [m], bt(du) + 0.2, 0.07, 0.08)

# process words: timpani + brass hit; other cuts: muted click on every other
for i, cb in enumerate(CUT_BEATS):
    root, ch = chord_at(cb)
    if cb in CHAP_BEATS:
        timpani(bt(cb), root if root >= 34 else root + 12, 0.75 if cb == 0 else 0.9)
        brass(bt(cb), [ch[0] - 12, ch[1] - 12, ch[2] - 12, ch[0]], 0.7, 0.12 if cb else 0.09)
    elif i % 2 == 1:
        click(bt(cb), 0.06, (-0.2, 0.2)[(i // 2) % 2])

# logo: timpani + brass chord, strings, piano on the stamp and the bar
timpani(END, 36, 1.0)
brass(END, [48, 55, 60, 63, 67], 1.4, 0.12)
strings(END, [48, 55, 60, 63, 67, 74], DUR - END, 0.09, 0.3)
bass(END, 24, 3.5, 0.32)
piano(END + 0.95, 72, 0.12, 3.0); piano(END + 0.95, 60, 0.1, 3.0)
piano(END + 1.4, 79, 0.08, 3.0); piano(END + 2.4, 84, 0.05, 2.5)

# faint vinyl texture
crack = np.zeros(N, np.float32)
idx = rng.integers(0, N, int(DUR * 25)); crack[idx] = rng.uniform(-1, 1, len(idx))
hiss = filt(rng.normal(0, 1, N).astype(np.float32), lo=3000, hi=9000) * 0.02
vin = filt(crack, lo=1500, hi=8000) * 0.5 + hiss
DRY[0] += vin * 0.08; DRY[1] += np.roll(vin, 300) * 0.08


# ------------------------------------------------------------- mix
def reverb(x, sec=1.8, seed=0):
    r = np.random.default_rng(seed); n = int(sec * SR); t = tt(n)
    ir = filt(r.normal(0, 1, n).astype(np.float32) * np.exp(-t * 6.9 / sec), lo=250, hi=6500)
    ir[:int(0.02 * SR)] = 0
    m = len(x) + n
    return (np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)] / np.sqrt((ir ** 2).sum())).astype(np.float32)


drums = np.stack([np.tanh(c * 1.2) for c in DRUM])
mix = DRY + BASS + drums + np.stack([reverb(REV[0], seed=1), reverb(REV[1], seed=2)]) * 0.26
mix = np.stack([filt(c, lo=28, hi=15500) for c in mix])
mix /= np.abs(mix).max() + 1e-9
mix = np.tanh(mix * 1.6) / np.tanh(1.6)
fade = np.ones(N, np.float32); nf = int(0.7 * SR); fade[-nf:] = np.linspace(1, 0, nf) ** 2
fade[:int(0.01 * SR)] = np.linspace(0, 1, int(0.01 * SR))
mix = mix * fade / np.abs(mix).max() * 0.89
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype(np.int16).tobytes())
print("wrote", sys.argv[1], f"{DUR:.3f}s")
