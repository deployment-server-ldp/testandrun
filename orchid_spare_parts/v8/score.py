#!/usr/bin/env python3
"""Original score for Orchid spot #7 "Silhouette": 118 BPM, A minor, cinematic progressive house.
Felt-piano hook, off-beat pluck bass, supersaw arp with an opening filter, sidechained pad,
four-on-the-floor kick with claps and hats, piano-and-sub impacts on the process words, a short
breakdown on PROFILING and a snare fill into the logo. No whooshes or risers.
usage: score.py OUT.wav"""
import sys, wave
import numpy as np

SR = 48000
BEAT = 60 / 118
BAR = 4 * BEAT
CUT_BEATS = [0, 4, 8, 12, 16, 20, 24, 28, 32]
CHAP_BEATS = [0, 4, 20, 28]  # CAD DESIGN, CNC MILLING, POCKET MILLING, PROFILING
END = 36 * BEAT
DUR = 44 * BEAT
N = int(SR * DUR)
rng = np.random.default_rng(118)
DRY = np.zeros((2, N), np.float32); DRUM = np.zeros((2, N), np.float32); REV = np.zeros((2, N), np.float32)
PAD = np.zeros((2, N), np.float32)


def hz(m): return 440.0 * 2 ** ((m - 69) / 12)
def tt(n): return np.arange(n, dtype=np.float32) / SR


def add(sig, t0, g=1.0, pan=0.0, rev=0.2, bus=None):
    i = int(round(t0 * SR))
    if i >= N or i < 0: return
    sig = sig[:N - i] * g
    lr = (np.sqrt(0.5 * (1 - pan)), np.sqrt(0.5 * (1 + pan)))
    b = {"drum": DRUM, "pad": PAD}.get(bus, DRY)
    for c in range(2):
        b[c, i:i + len(sig)] += sig * lr[c]
        REV[c, i:i + len(sig)] += sig * lr[c] * rev


def filt(x, lo=None, hi=None):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR); m = np.ones_like(f)
    if hi: m /= np.sqrt(1 + (f / hi) ** 4)
    if lo: m /= np.sqrt(1 + (lo / np.maximum(f, 1e-3)) ** 4)
    return np.fft.irfft(X * m, len(x)).astype(np.float32)


def saw(f, n, harm=30, det=0.0):
    t = tt(n); f = f * 2 ** (det / 1200); o = np.zeros(n, np.float32); ph = rng.uniform(0, 6)
    for h in range(1, harm + 1):
        if f * h > 15000: break
        o += np.sin(2 * np.pi * f * h * t + ph * h) / h
    return o * 0.6


# ------------------------------------------------------------- instruments
def piano(t0, m, g=0.2, dur=2.5, pan=0.0):
    """soft felt piano: inharmonic partials, hammer softness, fast-then-slow decay"""
    n = int(dur * SR); t = tt(n); f = hz(m); s = np.zeros(n, np.float32)
    for h, a in ((1, 1.0), (2, 0.45), (3, 0.2), (4, 0.1), (5, 0.05)):
        fh = f * h * np.sqrt(1 + 0.0004 * h * h)
        s += a * np.sin(2 * np.pi * fh * t) * np.exp(-t * (1.2 + 0.9 * h))
    s *= (0.6 * np.exp(-t * 6) + 0.4) * np.minimum(1, t / 0.004)
    s *= np.minimum(1, (dur - t) / 0.08)
    add(filt(s, hi=4500), t0, g, pan, 0.45)


def kick(t0, g=0.9):
    n = int(0.4 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(48 + 110 * np.exp(-t * 38)) / SR) * np.exp(-t * 7)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=1500, hi=6000) * np.exp(-t * 200) * 0.25
    add(np.tanh(s * 1.6), t0, g, 0, 0.0, bus="drum")


def clap(t0, g=0.32):
    n = int(0.35 * SR); t = tt(n); s = np.zeros(n, np.float32)
    nz = filt(rng.normal(0, 1, n).astype(np.float32), lo=900, hi=7000)
    for k, d in enumerate((0, 0.009, 0.018, 0.027)):
        i = int(d * SR); e = np.exp(-(t[:n - i]) * (60 if k < 3 else 16))
        s[i:] += nz[:n - i] * e * (0.7 if k < 3 else 1.0)
    add(s, t0, g, 0.05, 0.3, bus="drum")


def hat(t0, g=0.06, open_=False):
    n = int((0.22 if open_ else 0.05) * SR); t = tt(n)
    s = filt(rng.normal(0, 1, n).astype(np.float32), lo=7000, hi=14000) * np.exp(-t * (18 if open_ else 80))
    add(s, t0, g, rng.uniform(-0.3, 0.3), 0.05, bus="drum")


def snare(t0, g=0.3):
    n = int(0.25 * SR); t = tt(n)
    s = filt(rng.normal(0, 1, n).astype(np.float32), lo=250, hi=7000) * np.exp(-t * 22)
    s += np.sin(2 * np.pi * 200 * t) * np.exp(-t * 30) * 0.5
    add(s.astype(np.float32), t0, g, 0, 0.25, bus="drum")


def pbass(t0, m, g=0.32, dur=None):
    dur = dur or BEAT * 0.42
    n = int(dur * SR); t = tt(n)
    s = saw(hz(m), n, 20, -4) + saw(hz(m), n, 20, 4) + 0.6 * np.sin(2 * np.pi * hz(m - 12) * t)
    s = filt(s, hi=700) * np.exp(-t * 5) * np.minimum(1, t / 0.003) * np.minimum(1, (dur - t) / 0.02)
    add(s, t0, g, 0, 0.03)


def pluck(t0, m, g=0.06, cut=2000, pan=0.0):
    n = int(0.4 * SR); t = tt(n); s = np.zeros(n, np.float32)
    for d in (-12, -4, 4, 12): s += saw(hz(m), n, 28, d)
    s = filt(s / 4, hi=cut) * np.exp(-t * 9) * np.minimum(1, t / 0.002)
    add(s, t0, g, pan, 0.35)


def pad(t0, notes, dur, g=0.12, att=0.6):
    n = int(dur * SR); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-10, 0, 10): s += saw(hz(m), n, 14, d)
    t = tt(n); e = np.minimum(1, t / att) * np.minimum(1, (dur - t) / 0.4)
    s = filt(s, lo=150, hi=2400) / (3 * len(notes)) * e
    add(s, t0, g, -0.4, 0.5, bus="pad"); add(np.roll(s, 700), t0, g, 0.4, 0.5, bus="pad")


def impact(t0, g=1.0, root=33):
    """process-word hit: sub thud + low piano octave + clap stack (no noise sweep)"""
    n = int(1.8 * SR); t = tt(n)
    sb = np.sin(2 * np.pi * np.cumsum(30 + 70 * np.exp(-t * 12)) / SR) * np.exp(-t * 2.0)
    add(np.tanh(sb * 1.4).astype(np.float32), t0, 0.85 * g, 0, 0.05)
    kick(t0, 0.9 * g)
    piano(t0, root, 0.3 * g, 3.0); piano(t0, root + 12, 0.25 * g, 3.0); piano(t0, root + 19, 0.12 * g, 3.0)
    clap(t0, 0.25 * g)


# ------------------------------------------------------------- arrangement (Am - F - C - G)
PROG = [(45, [57, 60, 64, 69]), (41, [57, 60, 65, 69]), (36, [55, 60, 64, 67]), (43, [55, 59, 62, 67])]
ARP = [0, 2, 3, 2, 1, 2, 3, 1]
BRK0, BRK1 = 28 * BEAT, 32 * BEAT  # breakdown under PROFILING

nb = int(np.ceil(END / BAR))
for b in range(nb):
    t0 = b * BAR
    root, ch = PROG[b % 4]
    pad(t0, ch, min(BAR + 0.2, END - t0 + 0.1), 0.10 if t0 < BAR else 0.13)
    for k in range(4):  # off-beat pluck bass
        tb = t0 + k * BEAT + BEAT / 2
        if t0 >= BAR and tb < END - 1.5 * BEAT and not (BRK0 <= tb < BRK0 + 2 * BEAT):
            pbass(tb, root - 12 if root > 40 else root, 0.34)
    for k in range(8):  # arp in 8ths, 16ths from the second half
        tk = t0 + k * BEAT / 2
        if tk >= END - 1.5 * BEAT: break
        cut = 900 + 3200 * min(1, tk / (24 * BEAT))
        m = ch[ARP[k] % 4] + 12
        pluck(tk, m, 0.055, cut, (-0.3, 0.3)[k % 2])
        if tk >= 12 * BEAT and not (BRK0 <= tk < BRK1):
            pluck(tk + BEAT / 4, ch[(ARP[k] + 1) % 4] + 12, 0.035, cut, (0.3, -0.3)[k % 2])

# drums
for beat in range(0, 36):
    tb = beat * BEAT
    if tb >= END - 2 * BEAT: break
    brk = BRK0 <= tb < BRK1
    if beat >= 4 and not brk: kick(tb, 0.85)
    if beat >= 8 and beat % 2 == 1 and not brk: clap(tb, 0.3)
    if beat >= 8 and not brk: hat(tb + BEAT / 2, 0.07, open_=True)
    if beat >= 12:
        for k in (0, 1, 3): hat(tb + k * BEAT / 4, 0.035 if brk else 0.05)
    if beat < 4: hat(tb + BEAT / 2, 0.035)
# snare fill into the logo (8ths then 16ths, growing)
for k in range(12):
    o = (k * 0.5 if k < 4 else 2 + (k - 4) * 0.25)
    snare(END - 4 * BEAT + o * BEAT, 0.12 + 0.025 * k)

# felt-piano hook from POCKET MILLING
HOOK = [(0, 76), (0.75, 74), (1.5, 72), (2, 69), (3, 72), (4, 74), (4.75, 72), (5.5, 76), (6, 79), (7, 76)]
for off, m in HOOK:
    piano(CHAP_BEATS[2] * BEAT + off * BEAT, m, 0.16, 2.0, 0.15)
# breakdown: piano chords carry it
for k, (root, ch) in enumerate(PROG[:2]):
    for j, m in enumerate(ch): piano(BRK0 + k * BAR + j * 0.02, m, 0.1, BAR, -0.3 + 0.2 * j)

# cuts land on a piano note; process words get the impact
for cb in CUT_BEATS:
    root, ch = PROG[int(cb * BEAT // BAR + 1e-6) % 4]
    if cb in CHAP_BEATS:
        impact(cb * BEAT, 0.6 if cb == 0 else 0.9, root - 12 if root > 40 else root)
    else:
        piano(cb * BEAT, ch[-1] + 12, 0.12, 1.8, -0.2)

# logo: impact, Am(add9) pad, piano arpeggio rising with ORCHID, high note on the glint
impact(END, 1.15, 33)
pad(END, [45, 57, 64, 69, 71, 72], DUR - END, 0.2, 0.2)
for k, m in enumerate([57, 60, 64, 69, 71, 72, 76, 81]):
    piano(END + 1.35 + k * 0.08, m, 0.1, 2.6, -0.5 + k * 0.14)
piano(END + 2.5, 88, 0.08, 2.0)


# ------------------------------------------------------------- mix
def reverb(x, sec=2.4, seed=0):
    r = np.random.default_rng(seed); n = int(sec * SR); t = tt(n)
    ir = filt(r.normal(0, 1, n).astype(np.float32) * np.exp(-t * 6.9 / sec), lo=200, hi=6500)
    ir[:int(0.015 * SR)] = 0
    m = len(x) + n
    return (np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)] / np.sqrt((ir ** 2).sum())).astype(np.float32)


# sidechain pump on pad and music, keyed to the kick grid (not in the breakdown/logo)
duck = np.ones(N, np.float32)
for beat in range(4, 36):
    tb = beat * BEAT
    if BRK0 <= tb < BRK1 or tb >= END - 2 * BEAT: continue
    i = int(tb * SR); n = int(BEAT * SR)
    seg = 1 - 0.55 * np.exp(-np.arange(min(n, N - i)) / (0.09 * SR))
    duck[i:i + len(seg)] = np.minimum(duck[i:i + len(seg)], seg)
drums = np.stack([np.tanh(c * 1.2) for c in DRUM])
mix = DRY * (0.5 + 0.5 * duck) + PAD * duck + drums + np.stack([reverb(REV[0], seed=1), reverb(REV[1], seed=2)]) * 0.25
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
