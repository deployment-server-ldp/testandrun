#!/usr/bin/env python3
"""Original score for Orchid spot #21 "Batch": 121 BPM melodic techno, E minor.
A rumbling four-on-the-floor kick, off-beat hats, a rolling off-beat bass in sixteenths, a
hypnotic sixteenth arpeggio whose filter breathes over each bar, a wide dark pad, claps with a
long tail, and from the pocket close-up on a haunting saw-pluck lead. The CAD opening is pad +
arp + a soft kick; the full groove drops with the machining section. Each section change (the
tray flip) gets a hit on the downbeat: a deep boom, a long-tail clap and a wide chord stab. The
logo gets a final hit and a held chord. No whooshes or risers.
usage: score.py OUT.wav"""
import sys, wave
import numpy as np

SR = 48000
BEAT = 60 / 121
CUT_BEATS = [0, 5, 10, 16, 24, 30, 36, 42, 48, 50, 54, 59]
SEC_BEATS = [16, 36, 48]        # machining starts, pocket close-up, finished parts
ENDB = 64
END = ENDB * BEAT
DUR = 76 * BEAT
N = int(SR * DUR)
rng = np.random.default_rng(121)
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
def kick(t0, g=0.85, rumble=True):
    n = int(0.45 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(48 + 120 * np.exp(-t * 30)) / SR) * np.exp(-t * 7)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=1800, hi=6500) * np.exp(-t * 230) * 0.22
    add(np.tanh(s * 1.7), t0, g, 0, 0.0, bus="drum")
    if rumble:   # dark low tail, the melodic-techno "rumble"
        r = filt(np.sin(2 * np.pi * 44 * t) * np.exp(-t * 6) + rng.normal(0, 0.2, n).astype(np.float32) * np.exp(-t * 8), hi=160)
        add(r.astype(np.float32), t0 + BEAT * 0.25, g * 0.35, 0, 0.0, bus="bass")


def clap(t0, g=0.2, rev=0.7):
    n = int(0.3 * SR); t = tt(n); s = np.zeros(n, np.float32)
    nz = filt(rng.normal(0, 1, n).astype(np.float32), lo=1100, hi=7500)
    for k, d in enumerate((0, 0.01, 0.02, 0.03)):
        i = int(d * SR); s[i:] += nz[:n - i] * np.exp(-t[:n - i] * (80 if k < 3 else 14))
    add(s * 0.6, t0, g, 0.05, rev, bus="drum")


def hat(t0, g=0.03, pan=0.2, open_=False):
    n = int((0.16 if open_ else 0.045) * SR); t = tt(n)
    s = filt(rng.normal(0, 1, n).astype(np.float32), lo=7500, hi=15000) * np.exp(-t * (22 if open_ else 110))
    add(s, t0, g, pan, 0.08, bus="drum")


def boom(t0, g=0.85):
    n = int(2.2 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(33 + 75 * np.exp(-t * 8)) / SR) * np.exp(-t * 1.8)
    add(np.tanh(s * 1.6).astype(np.float32), t0, g, 0, 0.2, bus="drum")


# ------------------------------------------------------------- tonal
def rbass(t0, m, dur, g=0.22):
    n = int(dur * SR); t = tt(n)
    s = saw(hz(m), n, 14) * 0.6 + np.sin(2 * np.pi * hz(m) * t)
    s = filt(s, hi=700) * np.exp(-t * 14) * np.minimum(1, t / 0.002) * np.minimum(1, (dur - t) / 0.008)
    add(np.tanh(s * 1.8).astype(np.float32), t0, g, 0, 0.0, bus="bass")


def arp(t0, m, cut, g=0.04, pan=0.0):
    n = int(0.25 * SR); t = tt(n)
    s = saw(hz(m), n, 30, 5) + saw(hz(m), n, 30, -5)
    s = filt(s, lo=250, hi=cut, bp=[(cut, cut * 0.15, 1.8)]) * np.exp(-t * 13) * np.minimum(1, t / 0.002)
    add(s.astype(np.float32), t0, g, pan, 0.45)


def pad(t0, notes, dur, g=0.045, att=0.8):
    n = int(dur * SR); s = np.zeros(n, np.float32); t = tt(n)
    for m in notes:
        for d in (-12, -4, 4, 12): s += saw(hz(m), n, 16, d)
    s = filt(s, lo=150, hi=1800, bp=[(700, 300, 0.6)]) / (4 * len(notes))
    s *= np.minimum(1, t / att) * np.minimum(1, (dur - t) / 0.5)
    add(s, t0, g, -0.5, 0.9); add(np.roll(s, 1300), t0, g, 0.5, 0.9)


def pluck_lead(t0, m, dur, g=0.055):
    n = int(dur * SR); t = tt(n)
    s = saw(hz(m), n, 30, 6) + saw(hz(m), n, 30, -6) + 0.4 * saw(hz(m + 12), n, 20)
    cut = 900 + 3200 * np.exp(-t * 6)
    s = filt(s, hi=3800) * (0.5 + 0.5 * cut / cut.max()) * np.exp(-t * 2.2)
    s *= np.minimum(1, t / 0.004) * np.minimum(1, (dur - t) / 0.06)
    add(s.astype(np.float32), t0, g, 0.15, 0.65)


def stab(t0, notes, g=0.08, dur=0.8):
    n = int(dur * SR); t = tt(n); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-9, 9): s += saw(hz(m), n, 28, d)
    s = filt(s / (2 * len(notes)), lo=180, hi=5000) * np.exp(-t * 4) * np.minimum(1, t / 0.003)
    add(s, t0, g, -0.3, 0.8); add(np.roll(s, 500), t0, g, 0.3, 0.8)


# ------------------------------------------------------------- arrangement: Em - C - G - D, one bar each
PROG = [(40, [59, 64, 67, 71]), (36, [60, 64, 67, 72]), (43, [59, 62, 67, 71]), (38, [57, 62, 66, 69])]
MACH, POCK, FIN = SEC_BEATS


def chord_at(b): return PROG[int(b // 4) % 4]


for b0 in range(0, ENDB, 4):
    root, ch = chord_at(b0)
    lift = 1.0 if b0 < POCK else 1.1
    pad(bt(b0), [m - 12 for m in ch], bt(4) + 0.5, (0.055 if b0 < MACH else 0.045) * lift)
    # arpeggio: minor-key hypnotic pattern, filter breathing over the bar
    tones = [ch[0], ch[2], ch[1] + 12, ch[2], ch[3], ch[2], ch[1] + 12, ch[0] + 12]
    for k in range(16):
        cut = 900 + 2400 * (0.5 - 0.5 * np.cos(2 * np.pi * k / 16)) * (1.0 if b0 >= MACH else 0.6)
        arp(bt(b0 + k / 4), tones[k % 8], cut, (0.04 if k % 4 else 0.05) * lift, (-0.3, 0.3)[k % 2])
    if b0 >= MACH:
        for k in range(16):
            if k % 4 == 0: continue             # rolling bass: rests on the beat, under the kick
            rbass(bt(b0 + k / 4), root - 12 + 12, BEAT / 4 * 0.85, 0.2 if k % 4 != 2 else 0.24)

# lead from the pocket close-up: a slow, haunting 8-bar line
LEAD = [(0, 76, 2.5), (2.5, 74, 1.5), (4, 71, 3.0), (7, 74, 1.0), (8, 79, 2.5), (10.5, 78, 1.5), (12, 76, 4.0)]
for b0 in range(POCK, ENDB, 16):
    for off, m, du in LEAD:
        if b0 + off >= ENDB: break
        pluck_lead(bt(b0 + off), m, bt(du) * 0.95, 0.055)

# drums
for b8 in range(0, ENDB * 2):
    b = b8 / 2; rel = b % 4
    if b >= ENDB - 0.5: break
    if rel == int(rel): kick(bt(b), 0.85 if b >= MACH else 0.6, rumble=b >= MACH)
    if b < MACH:
        if b8 % 2 and b >= 8: hat(bt(b), 0.02)
        continue
    if b8 % 2: hat(bt(b), 0.032, open_=True)
    else: hat(bt(b) + BEAT / 4, 0.016, -0.25)
    if rel in (1, 3): clap(bt(b), 0.18)

# section hits on the downbeat
for sb in SEC_BEATS:
    root, ch = chord_at(sb)
    boom(bt(sb), 0.85); clap(bt(sb), 0.24, rev=1.2)
    stab(bt(sb), [m + 12 for m in ch], 0.085)
# a short arp accent on the other cuts
for cb in CUT_BEATS:
    if cb not in SEC_BEATS and cb > 0:
        root, ch = chord_at(cb); hat(bt(cb), 0.03, 0, open_=True)

# logo
boom(END, 1.0); kick(END, 0.85, rumble=True); clap(END, 0.24, rev=1.2)
stab(END, [71, 76, 79, 83], 0.09, 1.2)
pad(END, [40, 52, 59, 64, 67, 71], DUR - END, 0.09, 0.3)
rbass(END, 28 + 12, 2.5, 0.25)
for k, m in enumerate([76, 79, 83, 88]):
    arp(END + 0.8 + k * 0.124 * 2, m, 3000, 0.045, (-0.3, 0.3)[k % 2])
pluck_lead(END + 1.6, 76, 3.0, 0.05)


# ------------------------------------------------------------- mix
def reverb(x, sec=3.0, seed=0):
    r = np.random.default_rng(seed); n = int(sec * SR); t = tt(n)
    ir = filt(r.normal(0, 1, n).astype(np.float32) * np.exp(-t * 6.9 / sec), lo=250, hi=7000)
    ir[:int(0.02 * SR)] = 0
    m = len(x) + n
    return (np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)] / np.sqrt((ir ** 2).sum())).astype(np.float32)


duck = np.ones(N, np.float32)
for beat in range(0, ENDB):
    i = int(bt(beat) * SR); n = int(BEAT * SR)
    seg = 1 - 0.42 * np.exp(-np.arange(min(n, N - i)) / (0.09 * SR))
    duck[i:i + len(seg)] = np.minimum(duck[i:i + len(seg)], seg)
drums = np.stack([np.tanh(c * 1.2) for c in DRUM])
mix = DRY * (0.5 + 0.5 * duck) + BASS * (0.6 + 0.4 * duck) + drums + np.stack([reverb(REV[0], seed=1), reverb(REV[1], seed=2)]) * 0.26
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
