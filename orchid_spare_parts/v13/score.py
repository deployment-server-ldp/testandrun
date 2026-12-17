#!/usr/bin/env python3
"""Original score for Orchid spot #12 "Ribbon": 172 BPM, E minor, liquid drum & bass.
Two-step breakbeat (kick on 1 and the "and" of 3, snare on 2 and 4), ghost snares, ride and
shuffled hats, a warm reese bass with sub, Rhodes chords, a soft vocal-like pad, and a
glassy pluck arpeggio. Process words get a sub drop + big snare crack + low tom; other cuts
get a short rim. A two-beat pickup puts every process word and the logo on a downbeat.
No whooshes or risers.
usage: score.py OUT.wav"""
import sys, wave
import numpy as np

SR = 48000
BEAT = 60 / 172
CUT_BEATS = [0, 14, 22, 30, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 74, 78, 82, 84, 86, 90, 94, 98, 102, 106,
             110, 114, 118, 122, 126, 130, 134, 138, 142]
CHAP_BEATS = [0, 30, 82, 110, 130]  # CAD DESIGN, CNC MILLING, GROOVING, DETAILING, FINISHED
OFF = 2
ENDB = 146
END = ENDB * BEAT
DUR = 162 * BEAT
N = int(SR * DUR)
rng = np.random.default_rng(172)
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
def kick(t0, g=0.85):
    n = int(0.28 * SR); t = tt(n)
    s = np.sin(2 * np.pi * np.cumsum(50 + 160 * np.exp(-t * 50)) / SR) * np.exp(-t * 11)
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=2500, hi=9000) * np.exp(-t * 350) * 0.3
    add(np.tanh(s * 1.8), t0, g, 0, 0.0, bus="drum")


def snare(t0, g=0.45, ghost=False):
    n = int(0.3 * SR); t = tt(n)
    body = np.sin(2 * np.pi * np.cumsum(190 + 60 * np.exp(-t * 60)) / SR) * np.exp(-t * 28)
    nz = filt(rng.normal(0, 1, n).astype(np.float32), lo=1200, hi=10000) * np.exp(-t * (40 if ghost else 17))
    s = body * 0.7 + nz
    add(np.tanh(s * 1.4).astype(np.float32), t0, g * (0.25 if ghost else 1), 0.05, 0.06 if ghost else 0.22, bus="drum")


def hat(t0, g=0.04, pan=0.25, open_=False):
    n = int((0.18 if open_ else 0.035) * SR); t = tt(n)
    s = filt(rng.normal(0, 1, n).astype(np.float32), lo=7500, hi=15000) * np.exp(-t * (22 if open_ else 120))
    add(s, t0, g, pan, 0.04, bus="drum")


def ride(t0, g=0.035):
    n = int(0.5 * SR); t = tt(n)
    s = sum(np.sin(2 * np.pi * f * t + i) for i, f in enumerate((3120, 4410, 5230, 6870))) * 0.15
    s += filt(rng.normal(0, 1, n).astype(np.float32), lo=6000, hi=14000) * 0.4
    add((s * np.exp(-t * 7)).astype(np.float32), t0, g, -0.35, 0.15, bus="drum")


def rim(t0, g=0.08, pan=0.2):
    n = int(0.08 * SR); t = tt(n)
    s = (np.sin(2 * np.pi * 1650 * t) * 0.6 + filt(rng.normal(0, 1, n).astype(np.float32), lo=2500, hi=9000)) * np.exp(-t * 90)
    add(s.astype(np.float32), t0, g, pan, 0.3, bus="drum")


def impact(t0, g=1.0):
    """process-word hit: sub drop + big snare crack + low tom, with a long reverb tail."""
    n = int(1.8 * SR); t = tt(n)
    subd = np.sin(2 * np.pi * np.cumsum(28 + 60 * np.exp(-t * 6)) / SR) * np.exp(-t * 1.8)
    add(np.tanh(subd * 1.5).astype(np.float32), t0, 0.7 * g, 0, 0.05, bus="drum")
    k = int(0.9 * SR); tk = tt(k)
    crack = filt(rng.normal(0, 1, k).astype(np.float32), lo=900, hi=9000) * np.exp(-tk * 9)
    crack += np.sin(2 * np.pi * np.cumsum(220 + 120 * np.exp(-tk * 40)) / SR) * np.exp(-tk * 20)
    add(np.tanh(crack * 1.3).astype(np.float32) * 0.5, t0, g, 0, 0.7, bus="drum")
    tom = np.sin(2 * np.pi * np.cumsum(70 + 50 * np.exp(-tk * 18)) / SR) * np.exp(-tk * 6)
    add(np.tanh(tom * 1.6).astype(np.float32) * 0.5, t0, g, -0.1, 0.4, bus="drum")


# ------------------------------------------------------------- tonal
def reese(t0, m, dur, g=0.22):
    n = int(dur * SR); t = tt(n)
    s = saw(hz(m), n, 20, -9) + saw(hz(m), n, 20, 9)
    s = filt(s, hi=700) * np.minimum(1, t / 0.01) * np.minimum(1, (dur - t) / 0.03)
    s += np.sin(2 * np.pi * hz(m - 12) * t) * 0.9 * np.minimum(1, t / 0.01) * np.minimum(1, (dur - t) / 0.03)
    add(np.tanh(s * 1.3).astype(np.float32), t0, g, 0, 0.0, bus="bass")


def rhodes(t0, notes, dur, g=0.06):
    n = int(dur * SR); t = tt(n); s = np.zeros(n, np.float32)
    for m in notes:
        f = hz(m)
        s += np.sin(2 * np.pi * f * t + 0.9 * np.exp(-t * 4) * np.sin(2 * np.pi * f * t)) * np.exp(-t * 1.3)
        s += 0.12 * np.sin(2 * np.pi * f * 15 * t) * np.exp(-t * 35)
    trem = 1 + 0.15 * np.sin(2 * np.pi * 4.3 * t)
    s *= np.minimum(1, t / 0.004) * np.minimum(1, (dur - t) / 0.08)
    add(s * trem / len(notes), t0, g, -0.3, 0.45); add(s * (2 - trem) / len(notes), t0, g, 0.3, 0.45)


def vox(t0, notes, dur, g=0.05, att=0.5):
    n = int(dur * SR); s = np.zeros(n, np.float32)
    for m in notes:
        for d in (-7, 7): s += saw(hz(m), n, 22, d)
    t = tt(n)
    s = filt(s, bp=[(500, 120, 1.0), (900, 160, 0.7), (2400, 300, 0.2)]) / (2 * len(notes))
    s *= np.minimum(1, t / att) * np.minimum(1, (dur - t) / 0.6)
    add(s * 2.2, t0, g, -0.4, 0.7); add(np.roll(s, 900) * 2.2, t0, g, 0.4, 0.7)


def pluck(t0, m, g=0.05, pan=0.0):
    n = int(0.5 * SR); t = tt(n); f = hz(m)
    s = (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * f * 2 * t) + 0.15 * np.sin(2 * np.pi * f * 3 * t)) * np.exp(-t * 10)
    add((s * np.minimum(1, t / 0.002)).astype(np.float32), t0, g, pan, 0.5)


def bell(t0, m, g=0.06, pan=0.0):
    n = int(2.5 * SR); t = tt(n); f = hz(m)
    s = sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-t * d) for r, a, d in ((1, 1, 1.5), (2.76, 0.4, 3), (5.4, 0.2, 6)))
    add((s * np.minimum(1, t / 0.002)).astype(np.float32), t0, g, pan, 0.55)


# ------------------------------------------------------------- arrangement: Em9 - Cmaj7 - G - D/F#, 2 bars each
PROG = [(40, [55, 59, 62, 66]), (36, [55, 59, 64, 67]), (43, [54, 59, 62, 67]), (38, [54, 57, 62, 66])]
MILL, GROOVE, DETAIL, FIN = CHAP_BEATS[1:]


def chord_at(b):
    k = int((b - OFF) // 8) if b >= OFF else 0
    return PROG[k % 4]


# intro (CAD DESIGN): rhodes + vox + pluck, light ride; full beat from CNC MILLING
for b0 in range(OFF, ENDB, 8):
    root, ch = chord_at(b0)
    dur8 = bt(8) + 0.2
    rhodes(bt(b0), ch, dur8 * 0.6, 0.1 if b0 < MILL else 0.07 if b0 < FIN else 0.06)
    rhodes(bt(b0 + 5), ch[1:], bt(3) + 0.2, 0.045)
    vox(bt(b0), [ch[0] - 12 + 12, ch[2]], dur8, 0.035 if b0 < FIN else 0.06)
    if b0 < MILL:
        reese(bt(b0), root, bt(7.5), 0.14)
    if b0 >= MILL:
        # reese: root for 6 beats, slide-ish move on the last two
        reese(bt(b0), root, bt(5.5), 0.22)
        reese(bt(b0 + 5.5), root + (3 if b0 % 16 == OFF else 5), bt(2.5), 0.2)
rhodes(0, [52, 59, 62, 66], bt(OFF) + 0.3, 0.05)

for b2 in range(0, ENDB * 2):           # 8th grid
    b = b2 / 2
    beat = int(b)
    if beat < OFF or b >= ENDB - 2: continue
    rel = (b - OFF) % 4
    if beat < MILL:
        # half-time groove under the CAD shots: kick on 1, snare on 3, ride 8ths
        if b2 % 2 == 0: ride(bt(b), 0.035)
        if rel == 0: kick(bt(b), 0.7)
        if rel == 2 and beat >= OFF + 4: snare(bt(b), 0.32)
        if rel == 3.5: kick(bt(b), 0.4)
        if b >= MILL - 4 and rel in (1, 3): snare(bt(b), 0.3, ghost=True)
        continue
    if FIN <= b < FIN + 2: continue           # tiny drop on FINISHED
    if rel == 0 or rel == 2.5: kick(bt(b), 0.85)
    if rel in (1, 3): snare(bt(b), 0.42)
    if rel in (1.5, 3.5) and beat >= GROOVE: snare(bt(b + 0.25), 0.4, ghost=True)
    hat(bt(b), 0.045 if b2 % 2 == 1 else 0.03, (0.25, -0.15)[b2 % 2])
    if beat >= GROOVE: hat(bt(b + 0.25), 0.018, 0.3)
    if rel == 3.5 and beat >= DETAIL: hat(bt(b), 0.04, -0.3, open_=True)
    if b2 % 2 == 0 and beat >= DETAIL: ride(bt(b), 0.022)

# pluck arpeggio from GROOVING (16ths), 8ths in the intro
arp = [0, 2, 3, 1, 2, 3, 1, 0]
for b4 in range(0, ENDB * 4):
    b = b4 / 4
    if b < OFF or b >= ENDB - 1: continue
    root, ch = chord_at(b)
    if b < GROOVE:
        if b4 % 2 == 0 and b >= OFF + 8: pluck(bt(b), ch[arp[(b4 // 2) % 8]] + 12, 0.035, (-0.4, 0.4)[(b4 // 2) % 2])
    else:
        pluck(bt(b), ch[arp[b4 % 8]] + 12, 0.04 if b < FIN else 0.03, (-0.45, 0.45)[b4 % 2])

# lead-in to the logo: snare 8ths rising, no riser
for k in range(4):
    snare(bt(ENDB - 2 + k / 2), 0.2 + 0.08 * k)
kick(bt(ENDB - 2), 0.7)

# FINISHED: rhodes melody
for off, m in [(0, 79), (1, 78), (2, 76), (3, 74), (4, 76), (6, 71), (8, 79), (9, 81), (10, 83), (12, 81), (13, 79)]:
    rhodes(bt(FIN + off), [m], 1.0, 0.06)

for i, cb in enumerate(CUT_BEATS):
    if cb in CHAP_BEATS: impact(bt(cb), 0.8 if cb == 0 else 1.0)
    elif i % 2 == 1: rim(bt(cb), 0.07, (-0.2, 0.2)[(i // 2) % 2])

# logo
impact(END, 1.2)
vox(END, [47, 54, 59, 62, 66], DUR - END, 0.08, 0.3)
rhodes(END, [52, 59, 62, 66, 69], 4.0, 0.08)
reese(END, 28, 3.0, 0.2)
for k, m in enumerate([64, 67, 71, 74, 76, 79, 83, 86]):
    pluck(END + 0.75 + k * 0.07, m, 0.045, -0.5 + k * 0.14)
bell(END + 1.6, 76, 0.07); bell(END + 1.6, 64, 0.04)
bell(END + 2.5, 88, 0.04, 0.3)


# ------------------------------------------------------------- mix
def reverb(x, sec=2.4, seed=0):
    r = np.random.default_rng(seed); n = int(sec * SR); t = tt(n)
    ir = filt(r.normal(0, 1, n).astype(np.float32) * np.exp(-t * 6.9 / sec), lo=250, hi=7000)
    ir[:int(0.02 * SR)] = 0
    m = len(x) + n
    return (np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)] / np.sqrt((ir ** 2).sum())).astype(np.float32)


duck = np.ones(N, np.float32)
for b2 in range(OFF * 2, ENDB * 2):
    b = b2 / 2; rel = (b - OFF) % 4
    if b < MILL or not (rel == 0 or rel == 2.5): continue
    i = int(bt(b) * SR); n = int(BEAT * SR)
    seg = 1 - 0.45 * np.exp(-np.arange(min(n, N - i)) / (0.06 * SR))
    duck[i:i + len(seg)] = np.minimum(duck[i:i + len(seg)], seg)
drums = np.stack([np.tanh(c * 1.2) for c in DRUM])
mix = DRY * (0.5 + 0.5 * duck) + BASS * duck + drums + np.stack([reverb(REV[0], seed=1), reverb(REV[1], seed=2)]) * 0.25
mix = np.stack([filt(c, lo=28, hi=16500) for c in mix])
mix /= np.abs(mix).max() + 1e-9
mix = np.tanh(mix * 1.6) / np.tanh(1.6)
fade = np.ones(N, np.float32); nf = int(0.7 * SR); fade[-nf:] = np.linspace(1, 0, nf) ** 2
fade[:int(0.01 * SR)] = np.linspace(0, 1, int(0.01 * SR))
mix = mix * fade / np.abs(mix).max() * 0.89
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype(np.int16).tobytes())
print("wrote", sys.argv[1], f"{DUR:.3f}s")
