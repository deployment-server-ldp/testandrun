#!/usr/bin/env python3
"""Original score for the Orchid YouTube film "Doors": 128 BPM progressive house, A major.
Warm piano chords, a sidechained pad, a rolling off-beat bass, four-on-the-floor kick, claps on
2 and 4, shakers and open hats, a bright pluck motif and, in the last part, a soft supersaw
lead. The facility walk-in is piano + pad + a soft kick; the groove builds through CAD and
milling, opens up fully at work clamping, thins to piano and pluck over tool change / profile
milling (the kick stays), and returns in full for turning, finishing and gear hobbing. Chapter
changes that land on a bar get a low boom, a clap and a chord stab; the ones that land mid-bar
get a lighter piano accent. The logo gets a final hit and a held chord. No whooshes or risers.
usage: score.py OUT.wav"""
import sys, wave
import numpy as np

SR = 48000
BEAT = 60 / 128
CUT_BEATS = [0, 7, 12, 18, 24, 30, 36, 42, 48, 54, 59, 64, 70, 76, 82, 88, 94, 100, 106, 112, 118]
SEC_BEATS = [12, 24, 48, 64, 76, 82, 100, 106, 112]
ENDB = 124
END = ENDB * BEAT
DUR = 136 * BEAT
N = int(SR * DUR)
rng = np.random.default_rng(128)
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
    n = int(0.3 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(50 + 115 * np.exp(-t * 30)) / SR) * np.exp(-t * 8.5)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=1800, hi=7000) * np.exp(-t * 240) * 0.22
    add(np.tanh(s * 1.6), t0, g, 0, 0.0, bus="drum")


def clap(t0, g=0.2):
    n = int(0.3 * SR); t = tt(n); s = np.zeros(n, np.float32)
    nz = filt(rng.normal(0, 1, n).astype(np.float32), lo=1100, hi=8000)
    for k, d in enumerate((0, 0.009, 0.018, 0.027)):
        i = int(d * SR); s[i:] += nz[:n - i] * np.exp(-t[:n - i] * (85 if k < 3 else 16))
    add(s * 0.6, t0, g, 0.05, 0.45, bus="drum")


def hat(t0, g=0.03, pan=0.2, open_=False):
    n = int((0.18 if open_ else 0.04) * SR); t = tt(n)
    s = filt(rng.normal(0, 1, n).astype(np.float32), lo=7500, hi=15500) * np.exp(-t * (20 if open_ else 120))
    add(s, t0, g, pan, 0.05, bus="drum")


def shaker(t0, g=0.015, pan=-0.3):
    n = int(0.07 * SR); t = tt(n)
    s = filt(rng.normal(0, 1, n).astype(np.float32), lo=5000, hi=12000) * np.minimum(1, t / 0.012) * np.exp(-t * 55)
    add(s, t0, g, pan, 0.05, bus="drum")


def boom(t0, g=0.75):
    n = int(2.0 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(35 + 70 * np.exp(-t * 8)) / SR) * np.exp(-t * 2.0)
    add(np.tanh(s * 1.6).astype(np.float32), t0, g, 0, 0.2, bus="drum")


# ------------------------------------------------------------- tonal
def piano(t0, notes, dur, g=0.06, vel=1.0):
    n = int(dur * SR); t = tt(n); s = np.zeros(n, np.float32)
    for m in notes:
        f = hz(m)
        for h, a, d in ((1, 1.0, 1.2), (2, 0.45, 2.2), (3, 0.22, 3.4), (4, 0.12, 4.8), (5, 0.06, 6)):
            s += a * np.sin(2 * np.pi * f * h * t * (1 + 0.0004 * h * h)) * np.exp(-t * d * (0.7 + 0.3 * vel))
    s *= np.minimum(1, t / 0.003) * np.minimum(1, (dur - t) / 0.08)
    add(s / len(notes), t0, g * vel, -0.15, 0.5); add(np.roll(s, 240) / len(notes), t0, g * vel, 0.15, 0.5)


def pad(t0, notes, dur, g=0.04, att=0.6):
    n = int(dur * SR); s = np.zeros(n, np.float32); t = tt(n)
    for m in notes:
        for d in (-11, -3, 3, 11): s += saw(hz(m), n, 18, d)
    s = filt(s, lo=180, hi=2800) / (4 * len(notes))
    s *= np.minimum(1, t / att) * np.minimum(1, (dur - t) / 0.4)
    add(s, t0, g, -0.45, 0.8); add(np.roll(s, 1200), t0, g, 0.45, 0.8)


def obass(t0, m, dur, g=0.24):
    n = int(dur * SR); t = tt(n)
    s = saw(hz(m), n, 16) * 0.5 + np.sin(2 * np.pi * hz(m) * t)
    s = filt(s, hi=800) * np.exp(-t * 6) * np.minimum(1, t / 0.004) * np.minimum(1, (dur - t) / 0.01)
    add(np.tanh(s * 1.7).astype(np.float32), t0, g, 0, 0.0, bus="bass")


def pluck(t0, m, g=0.045, pan=0.0):
    n = int(0.5 * SR); t = tt(n)
    s = saw(hz(m), n, 30, 6) + saw(hz(m), n, 30, -6)
    cut = 600 + 4000 * np.exp(-t * 14)
    s = filt(s, hi=4500) * (0.35 + 0.65 * cut / cut.max()) * np.exp(-t * 7) * np.minimum(1, t / 0.002)
    add(s.astype(np.float32), t0, g, pan, 0.55)


def supersaw(t0, m, dur, g=0.035):
    n = int(dur * SR); t = tt(n); s = np.zeros(n, np.float32)
    for d in (-18, -9, 0, 9, 18): s += saw(hz(m), n, 26, d)
    s = filt(s / 5, lo=250, hi=5000) * np.minimum(1, t / 0.03) * np.minimum(1, (dur - t) / 0.1)
    add(s, t0, g, -0.25, 0.6); add(np.roll(s, 500), t0, g, 0.25, 0.6)


def stab(t0, notes, g=0.07, dur=0.7):
    n = int(dur * SR); t = tt(n); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-8, 8): s += saw(hz(m), n, 28, d)
    s = filt(s / (2 * len(notes)), lo=200, hi=6000) * np.exp(-t * 5) * np.minimum(1, t / 0.003)
    add(s, t0, g, -0.2, 0.6); add(np.roll(s, 400), t0, g, 0.2, 0.6)


# ------------------------------------------------------------- arrangement: F#m - D - A - E, one bar each
PROG = [(42, [61, 66, 69, 73]), (38, [62, 66, 69, 74]), (45, [61, 64, 69, 73]), (40, [59, 64, 68, 71])]
CAD, MILL, CLAMP, SLOT, TOOL, PROF, TURN, FIN, GEAR = SEC_BEATS


def chord_at(b): return PROG[int(b // 4) % 4]


def part(b):
    if b < CAD: return "intro"
    if b < CLAMP: return "build"
    if b < TOOL: return "full"
    if b < TURN: return "thin"
    return "final"


for b0 in range(0, ENDB, 4):
    root, ch = chord_at(b0); pt = part(b0)
    # piano: chord on 1, then the "and" of 2 and 3, a classic progressive rhythm
    for off, du, vel in ((0, 1.5, 1.0), (1.5, 1.0, 0.75), (2.5, 1.5, 0.85)):
        piano(bt(b0 + off), [m - 12 for m in ch[:3]] + [ch[3]], bt(du) + 0.2, 0.065 if pt in ("intro", "thin") else 0.05, vel)
    pad(bt(b0), [m - 12 for m in ch], bt(4) + 0.4, 0.05 if pt != "intro" else 0.055)
    if pt != "intro":
        for k in range(4):
            obass(bt(b0 + k + 0.5), root - 12 + 12, BEAT * 0.45, 0.24 if pt != "thin" else 0.18)
            if pt in ("full", "final"):
                obass(bt(b0 + k + 0.75), root - 12 + 24, BEAT * 0.22, 0.12)
    if pt in ("build", "full", "thin", "final"):
        mot = [ch[3] + 12, ch[2] + 12, ch[1] + 12, ch[2] + 12, ch[3] + 12, ch[2] + 12, ch[0] + 12, ch[1] + 12]
        for k, m in enumerate(mot):
            pluck(bt(b0 + k / 2 + 0.25 * (k % 2)), m, 0.042 if pt != "thin" else 0.05, (-0.3, 0.3)[k % 2])
    if pt == "final":
        supersaw(bt(b0), ch[3] + 12, bt(2), 0.03); supersaw(bt(b0 + 2), ch[2] + 12, bt(2), 0.03)

# drums
for b8 in range(0, ENDB * 2):
    b = b8 / 2; rel = b % 4; pt = part(b)
    if b >= ENDB - 0.5: break
    if rel == int(rel): kick(bt(b), 0.55 if pt == "intro" else 0.8)
    shaker(bt(b + 0.25), 0.014 if pt == "intro" else 0.016, (-0.3, 0.3)[b8 % 2])
    if pt == "intro": continue
    if b8 % 2: hat(bt(b), 0.03 if pt != "thin" else 0.022, open_=True)
    if pt in ("full", "final", "thin"):
        if rel in (1, 3): clap(bt(b), 0.19)
        hat(bt(b + 0.25), 0.014, -0.2)

# chapter hits
for sb in SEC_BEATS:
    root, ch = chord_at(sb)
    if sb % 4 == 0:
        boom(bt(sb), 0.75); clap(bt(sb), 0.22)
        stab(bt(sb), [m + 12 for m in ch], 0.07)
    else:
        piano(bt(sb), [m + 12 for m in ch[1:]], bt(2), 0.06, 1.0)
        hat(bt(sb), 0.035, 0, open_=True)

# logo
boom(END, 0.95); kick(END, 0.8); clap(END, 0.22)
stab(END, [69, 73, 76, 81], 0.08, 1.0)
pad(END, [45, 57, 61, 64, 69, 73], DUR - END, 0.09, 0.3)
piano(END, [45, 57, 61, 64, 69], DUR - END - 0.2, 0.08)
obass(END, 33 + 12, 2.5, 0.25)
for k, m in enumerate([73, 76, 81, 85]):
    pluck(END + 0.9 + k * 0.23, m, 0.045, (-0.3, 0.3)[k % 2])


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
    seg = 1 - 0.4 * np.exp(-np.arange(min(n, N - i)) / (0.1 * SR))
    duck[i:i + len(seg)] = np.minimum(duck[i:i + len(seg)], seg)
drums = np.stack([np.tanh(c * 1.2) for c in DRUM])
mix = DRY * (0.5 + 0.5 * duck) + BASS * (0.6 + 0.4 * duck) + drums + np.stack([reverb(REV[0], seed=1), reverb(REV[1], seed=2)]) * 0.25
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
