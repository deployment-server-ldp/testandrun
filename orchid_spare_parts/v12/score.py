#!/usr/bin/env python3
"""Original score for Orchid spot #11 "Toolpath": 129 BPM, D minor, melodic tech-house.
Four-on-the-floor kick, off-beat open hats, shaker, rolling off-beat bass, FM electric-piano
stabs, a marimba arpeggio, warm pad, and on every process word a deep boom with a metallic
"clank" (struck steel). A soft rim click sits on every other cut. The bar grid starts after a
two-beat pickup so every process word and the logo land on a downbeat. No whooshes or risers.
usage: score.py OUT.wav"""
import sys, wave
import numpy as np

SR = 48000
BEAT = 60 / 129
CUT_BEATS = [0, 4, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 60, 62, 64]
CHAP_BEATS = [0, 10, 26, 38, 54]  # CLAMPING, ZEROING, FACE MILLING, POCKETING, FINISHED
OFF = 2                          # pickup: bar 1 starts at beat 2
ENDB = 66
END = ENDB * BEAT
DUR = 78 * BEAT
N = int(SR * DUR)
rng = np.random.default_rng(129)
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


# ------------------------------------------------------------- instruments
def kick(t0, g=0.85):
    n = int(0.32 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(48 + 140 * np.exp(-t * 38)) / SR) * np.exp(-t * 9)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=2000, hi=8000) * np.exp(-t * 300) * 0.25
    add(np.tanh(s * 1.8), t0, g, 0, 0.0, bus="drum")


def clap(t0, g=0.28):
    n = int(0.3 * SR); t = tt(n); s = np.zeros(n, np.float32)
    nz = filt(rng.normal(0, 1, n).astype(np.float32), lo=1000, hi=7000)
    for k, d in enumerate((0, 0.007, 0.015, 0.022)):
        i = int(d * SR); s[i:] += nz[:n - i] * np.exp(-t[:n - i] * (80 if k < 3 else 18))
    add(s * 0.6, t0, g, -0.05, 0.3, bus="drum")


def ohat(t0, g=0.06):
    n = int(0.16 * SR); t = tt(n)
    s = filt(rng.normal(0, 1, n).astype(np.float32), lo=7000, hi=15000) * np.exp(-t * 26)
    add(s, t0, g, 0.15, 0.05, bus="drum")


def shaker(t0, g=0.025, pan=-0.3):
    n = int(0.06 * SR); t = tt(n)
    s = filt(rng.normal(0, 1, n).astype(np.float32), lo=5000, hi=12000) * np.minimum(1, t / 0.01) * np.exp(-t * 60)
    add(s, t0, g, pan, 0.03, bus="drum")


def rim(t0, g=0.08, pan=0.2):
    n = int(0.08 * SR); t = tt(n)
    s = (np.sin(2 * np.pi * 1700 * t) * 0.6 + filt(rng.normal(0, 1, n).astype(np.float32), lo=2500, hi=9000)) * np.exp(-t * 90)
    add(s.astype(np.float32), t0, g, pan, 0.25, bus="drum")


def bass(t0, m, dur, g=0.32):
    n = int(dur * SR); t = tt(n); f = hz(m)
    ph = 2 * np.pi * f * t
    s = np.sin(ph + 1.4 * np.exp(-t * 18) * np.sin(ph * 2)) + 0.5 * np.sin(ph / 2 * 2)
    s *= np.minimum(1, t / 0.004) * np.exp(-t * 5) * np.minimum(1, (dur - t) / 0.01)
    add(np.tanh(s * 1.5).astype(np.float32), t0, g, 0, 0.0, bus="bass")


def sub(t0, m, dur, g=0.25):
    n = int(dur * SR); t = tt(n)
    s = np.sin(2 * np.pi * hz(m) * t) * np.minimum(1, t / 0.01) * np.minimum(1, (dur - t) / 0.02)
    add(s.astype(np.float32), t0, g, 0, 0.0, bus="bass")


def epiano(t0, notes, dur, g=0.06, pan=0.0):
    n = int(dur * SR); t = tt(n); s = np.zeros(n, np.float32)
    for m in notes:
        f = hz(m)
        s += np.sin(2 * np.pi * f * t + 1.1 * np.exp(-t * 6) * np.sin(2 * np.pi * f * t)) * np.exp(-t * 2.2)
        s += 0.15 * np.sin(2 * np.pi * f * 14 * t) * np.exp(-t * 40)   # tine
    s *= np.minimum(1, t / 0.003) * np.minimum(1, (dur - t) / 0.05)
    add(s / len(notes), t0, g, pan - 0.25, 0.4); add(np.roll(s, 300) / len(notes), t0, g, pan + 0.25, 0.4)


def marimba(t0, m, g=0.09, pan=0.0):
    n = int(0.6 * SR); t = tt(n); f = hz(m)
    s = np.sin(2 * np.pi * f * t) * np.exp(-t * 9) + 0.35 * np.sin(2 * np.pi * f * 3.93 * t) * np.exp(-t * 30)
    s += 0.12 * np.sin(2 * np.pi * f * 9.2 * t) * np.exp(-t * 70)
    s *= np.minimum(1, t / 0.002)
    add(s.astype(np.float32), t0, g, pan, 0.35)


def pad(t0, notes, dur, g=0.05, att=0.6):
    n = int(dur * SR); t = tt(n); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-8, 0, 8):
            f = hz(m) * 2 ** (d / 1200); ph = rng.uniform(0, 6)
            for h in range(1, 9):
                s += np.sin(2 * np.pi * f * h * t + ph * h) / h
    s = filt(s, lo=150, hi=2200) / (3 * len(notes))
    s *= np.minimum(1, t / att) * np.minimum(1, (dur - t) / 0.6)
    add(s, t0, g, -0.35, 0.6); add(np.roll(s, 700), t0, g, 0.35, 0.6)


def bell(t0, m, g=0.07, pan=0.0):
    n = int(2.5 * SR); t = tt(n); f = hz(m)
    s = sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-t * d) for r, a, d in ((1, 1, 1.6), (2.76, 0.4, 3), (5.4, 0.2, 6), (8.9, 0.08, 9)))
    add((s * np.minimum(1, t / 0.002)).astype(np.float32), t0, g, pan, 0.5)


def impact(t0, g=1.0, root=38):
    """process-word hit: deep boom + struck-steel clank (inharmonic partials) + short noise body."""
    n = int(1.6 * SR); t = tt(n)
    boom = np.sin(2 * np.pi * np.cumsum(32 + 70 * np.exp(-t * 14)) / SR) * np.exp(-t * 2.4)
    add(np.tanh(boom * 1.6).astype(np.float32), t0, 0.75 * g, 0, 0.1, bus="drum")
    k = int(1.4 * SR); tk = tt(k); f0 = hz(root + 24)
    clank = sum(a * np.sin(2 * np.pi * f0 * r * tk + i) * np.exp(-tk * d)
                for i, (r, a, d) in enumerate(((1, 1, 4), (2.32, 0.7, 6), (3.91, 0.5, 9), (5.17, 0.35, 12), (7.6, 0.2, 18))))
    clank = clank * np.minimum(1, tk / 0.001) + filt(rng.normal(0, 1, k).astype(np.float32), lo=1500, hi=9000) * np.exp(-tk * 60) * 0.6
    add(clank.astype(np.float32) * 0.22, t0, g, 0.1, 0.55)
    body = filt(rng.normal(0, 1, k).astype(np.float32), lo=120, hi=2500) * np.exp(-tk * 18)
    add(body * 0.3, t0, g, 0, 0.3, bus="drum")


# ------------------------------------------------------------- arrangement: Dm - Bb - F - C
PROG = [(38, [62, 65, 69, 72]), (34, [62, 65, 70, 74]), (41, [60, 65, 69, 72]), (36, [60, 64, 67, 72])]


def chord_at(b):
    bar = int((b - OFF) // 4) if b >= OFF else 0
    return PROG[bar % 4]


ZERO, FACE, POCK, FIN = [b for b in CHAP_BEATS[1:]]
# pad all the way; louder at FINISHED
for bar_start in range(OFF, ENDB, 4):
    root, ch = chord_at(bar_start)
    pad(bt(bar_start), [ch[0] - 12, ch[1] - 12, ch[2] - 12], bt(4) + 0.3, 0.045 if bar_start < FIN else 0.07)
pad(0, [50, 57, 62], bt(OFF) + 0.3, 0.03, 0.2)

# drums
for b2 in range(0, ENDB * 4):           # 16th grid
    b = b2 / 4
    if b >= ENDB - 2: break
    pos = b2 % 4
    beat = int(b)
    inbar = (beat - OFF) % 4 if beat >= OFF else -1
    if beat < OFF: continue
    if pos == 0 and not (FIN <= beat < FIN + 2): kick(bt(b), 0.85 if beat >= ZERO else 0.7)
    if pos == 2 and beat >= OFF + 4: ohat(bt(b), 0.045 if beat < FACE else 0.055)
    if pos == 0 and inbar in (1, 3) and beat >= ZERO: clap(bt(b), 0.26)
    if beat >= FACE: shaker(bt(b), 0.022 if pos % 2 == 0 else 0.012, (-0.35, 0.35)[pos % 2])
    elif beat >= ZERO and pos % 2 == 1: shaker(bt(b), 0.02)
# two-beat lead-in to the logo: 16th kicks and claps rising, no riser
for k in range(8):
    b = ENDB - 2 + k / 4
    kick(bt(b), 0.35 + 0.05 * k)
    if k % 2 == 1: clap(bt(b), 0.14 + 0.02 * k)

# rolling bass: off-beat 8ths + 16th pickup, from ZEROING
for beat in range(OFF, ENDB - 1):
    if beat < ZERO and beat < OFF + 4: continue
    root, ch = chord_at(beat)
    if FIN <= beat < FIN + 2: continue
    bass(bt(beat + 0.5), root, BEAT * 0.42, 0.3)
    if beat >= FACE: bass(bt(beat + 0.75), root + 12 if beat % 2 else root, BEAT * 0.2, 0.16)
    sub(bt(beat), root - 12 if root > 36 else root, BEAT * 0.95, 0.16 if beat >= ZERO else 0.1)

# e-piano stabs (syncopated) from FACE MILLING
for bar_start in range(FACE, ENDB, 4):
    root, ch = chord_at(bar_start)
    for off, du in ((0, 0.4), (1.5, 0.35), (2.75, 0.5)):
        if bar_start + off < ENDB - 0.5: epiano(bt(bar_start + off), ch, du * BEAT + 0.25, 0.08 if bar_start < FIN else 0.06)

# marimba arpeggio: from ZEROING, 8ths; 16ths from POCKETING
for beat in range(0, ENDB - 1):
    root, ch = chord_at(beat)
    notes = [ch[0], ch[2], ch[3], ch[1] + 12]
    if beat < OFF:
        marimba(bt(beat), notes[beat] + 12, 0.06, 0.2); continue
    if beat < ZERO:
        marimba(bt(beat), notes[beat % 4], 0.05, (-0.3, 0.3)[beat % 2]); continue
    steps = 4 if beat >= POCK else 2
    for k in range(steps):
        marimba(bt(beat + k / steps), notes[(beat * steps + k) % 4] + (12 if k == steps - 1 and beat % 2 else 0),
                0.07 if beat < FIN else 0.055, (-0.4, 0.4)[k % 2])

# FINISHED: e-piano melody on top
for off, m in [(0, 81), (1, 79), (1.5, 77), (2, 76), (3, 77), (4, 74), (5, 77), (6, 79), (7, 81), (8, 84), (9, 81)]:
    epiano(bt(FIN + off), [m], 0.8, 0.07, 0.1)

# process words: impact; other cuts: a rim click on every other one
for i, cb in enumerate(CUT_BEATS):
    root, ch = chord_at(cb)
    if cb in CHAP_BEATS: impact(bt(cb), 0.8 if cb == 0 else 1.0, root)
    elif i % 2 == 0: rim(bt(cb), 0.07, (-0.2, 0.2)[(i // 2) % 2])

# logo: impact, Dm(add9) pad, marimba run under the raster, bell on the bar slot and on the glint
impact(END, 1.2, 38)
pad(END, [50, 57, 62, 64, 65], DUR - END, 0.09, 0.25)
sub(END, 26, 3.5, 0.22)
for k, m in enumerate([62, 65, 69, 72, 74, 77, 81, 84, 86]):
    marimba(END + 0.6 + k * 0.14, m, 0.07, -0.6 + k * 0.15)
bell(END + 2.0, 74, 0.08); bell(END + 2.0, 62, 0.05)
bell(END + 2.9, 86, 0.05, 0.3)
epiano(END + 2.0, [50, 57, 65, 69], 3.0, 0.08)


# ------------------------------------------------------------- mix
def reverb(x, sec=2.2, seed=0):
    r = np.random.default_rng(seed); n = int(sec * SR); t = tt(n)
    ir = filt(r.normal(0, 1, n).astype(np.float32) * np.exp(-t * 6.9 / sec), lo=250, hi=7000)
    ir[:int(0.02 * SR)] = 0
    m = len(x) + n
    return (np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)] / np.sqrt((ir ** 2).sum())).astype(np.float32)


duck = np.ones(N, np.float32)
for beat in range(OFF, ENDB):
    if FIN <= beat < FIN + 2: continue
    i = int(bt(beat) * SR); n = int(BEAT * SR)
    seg = 1 - 0.5 * np.exp(-np.arange(min(n, N - i)) / (0.07 * SR))
    duck[i:i + len(seg)] = np.minimum(duck[i:i + len(seg)], seg)
drums = np.stack([np.tanh(c * 1.2) for c in DRUM])
mix = DRY * (0.4 + 0.6 * duck) + BASS * duck + drums + np.stack([reverb(REV[0], seed=1), reverb(REV[1], seed=2)]) * 0.25
mix = np.stack([filt(c, lo=28, hi=17000) for c in mix])
mix /= np.abs(mix).max() + 1e-9
mix = np.tanh(mix * 1.6) / np.tanh(1.6)
fade = np.ones(N, np.float32); nf = int(0.7 * SR); fade[-nf:] = np.linspace(1, 0, nf) ** 2
fade[:int(0.01 * SR)] = np.linspace(0, 1, int(0.01 * SR))
mix = mix * fade / np.abs(mix).max() * 0.89
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype(np.int16).tobytes())
print("wrote", sys.argv[1], f"{DUR:.3f}s")
