#!/usr/bin/env python3
"""Original cinematic score + sound design for the Orchid Spare Parts spot (fully synthesised).

120 BPM, D minor. Hits are locked to the picture cuts in render_video.py.
usage: make_audio.py OUT.wav
"""
import sys, wave
import numpy as np

SR = 48000
DUR = 22.0
N = int(SR * DUR)
rng = np.random.default_rng(11)
L = np.zeros(N, np.float32)
R = np.zeros(N, np.float32)
REV = np.zeros((2, N), np.float32)  # reverb send bus
BEAT = 0.5

CUTS = [2.0, 4.0, 5.5, 7.0, 9.0, 10.5, 12.0, 13.5, 16.5, 18.0]
CUT_TYPE = {2.0: "impact", 4.0: "whip", 5.5: "zoom", 7.0: "whip", 9.0: "flash", 10.5: "impact",
            12.0: "whip", 13.5: "zoom", 16.5: "flash", 18.0: "impact"}


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def tt(n):
    return np.arange(n, dtype=np.float32) / SR


def add(sig, t0, gain=1.0, pan=0.0, rev=0.0):
    i = int(t0 * SR)
    if i >= N:
        return
    if i < 0:
        sig = sig[-i:]
        i = 0
    sig = sig[: N - i]
    gl, gr = gain * np.sqrt(0.5 * (1 - pan)), gain * np.sqrt(0.5 * (1 + pan))
    L[i:i + len(sig)] += sig * gl
    R[i:i + len(sig)] += sig * gr
    if rev:
        REV[0, i:i + len(sig)] += sig * gl * rev
        REV[1, i:i + len(sig)] += sig * gr * rev


def fft_filter(x, lo=None, hi=None):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    m = np.ones_like(f)
    if hi:
        m *= 1 / np.sqrt(1 + (f / hi) ** 4)
    if lo:
        m *= 1 / np.sqrt(1 + (lo / np.maximum(f, 1e-3)) ** 4)
    return np.fft.irfft(X * m, len(x)).astype(np.float32)


def sweep_filter(x, f0, f1, q=0.7, bandpass=False):
    """time-varying state-variable filter (cutoff exp-sweeps f0->f1)."""
    n = len(x)
    fc = f0 * (f1 / f0) ** (np.arange(n) / max(n - 1, 1))
    g = np.tan(np.pi * np.minimum(fc, SR * 0.45) / SR)
    k = 1 / q
    out = np.zeros(n, np.float32)
    ic1 = ic2 = 0.0
    for i in range(n):
        gi = g[i]
        a1 = 1 / (1 + gi * (gi + k))
        v3 = x[i] - ic2
        v1 = a1 * ic1 + gi * a1 * v3
        v2 = ic2 + gi * v1
        ic1 = 2 * v1 - ic1
        ic2 = 2 * v2 - ic2
        out[i] = v1 if bandpass else v2
    return out


def env_adsr(n, a, d, s, r_len):
    e = np.full(n, s, np.float32)
    na, nd, nr = int(a * SR), int(d * SR), int(r_len * SR)
    na = max(na, 1)
    e[:na] = np.linspace(0, 1, na)
    e[na:na + nd] = np.linspace(1, s, len(e[na:na + nd]))
    if nr > 0:
        e[-nr:] *= np.linspace(1, 0, nr)
    return e


def saw(freq, n, harmonics=40, detune_cents=0.0, phase=0.0):
    t = tt(n)
    f = freq * 2 ** (detune_cents / 1200)
    out = np.zeros(n, np.float32)
    for h in range(1, harmonics + 1):
        if f * h > SR * 0.45:
            break
        out += np.sin(2 * np.pi * f * h * t + phase * h) / h
    return out * 0.6


# ------------------------------------------------------------------ instruments
def kick(gain=1.0, t0=0.0, big=False):
    n = int(0.9 * SR)
    t = tt(n)
    f = 42 + 140 * np.exp(-t * (28 if not big else 18))
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t * (5.5 if not big else 3.2))
    click = fft_filter(rng.normal(0, 1, n).astype(np.float32), lo=2000) * np.exp(-t * 180) * 0.25
    sig = np.tanh((body + click) * 1.6)
    add(sig.astype(np.float32), t0, gain, 0, 0.08)


def taiko(t0, gain=1.0, pitch=70):
    n = int(1.2 * SR)
    t = tt(n)
    f = pitch * (1 + 0.6 * np.exp(-t * 30))
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 4)
    skin = fft_filter(rng.normal(0, 1, n).astype(np.float32), lo=150, hi=1800) * np.exp(-t * 22) * 0.6
    add(np.tanh((body + skin) * 1.3).astype(np.float32), t0, gain, rng.uniform(-0.2, 0.2), 0.35)


def snare(t0, gain=1.0):
    n = int(0.6 * SR)
    t = tt(n)
    nz = fft_filter(rng.normal(0, 1, n).astype(np.float32), lo=900, hi=9000) * np.exp(-t * 16)
    tone = np.sin(2 * np.pi * 190 * t) * np.exp(-t * 30) * 0.6
    add((nz + tone).astype(np.float32) * 0.8, t0, gain, 0, 0.5)


def hat(t0, gain=1.0, open_=False):
    n = int(0.25 * SR)
    t = tt(n)
    nz = fft_filter(rng.normal(0, 1, n).astype(np.float32), lo=7000) * np.exp(-t * (18 if open_ else 70))
    add(nz.astype(np.float32), t0, gain, rng.uniform(-0.5, 0.5), 0.1)


def tick(t0, gain=0.25, f=3200):
    n = int(0.05 * SR)
    t = tt(n)
    s = (np.sin(2 * np.pi * f * t) + 0.5 * np.sin(2 * np.pi * f * 2.01 * t)) * np.exp(-t * 140)
    add(s.astype(np.float32), t0, gain, rng.uniform(-0.6, 0.6), 0.4)


def metal_clang(t0, gain=1.0, f0=220):
    n = int(2.5 * SR)
    t = tt(n)
    s = np.zeros(n, np.float32)
    for ratio, amp, dec in [(1, 1, 2.2), (2.76, 0.7, 3.0), (5.40, 0.45, 4.5), (8.93, 0.3, 6), (13.34, 0.2, 9)]:
        s += amp * np.sin(2 * np.pi * f0 * ratio * t + rng.uniform(0, 6)) * np.exp(-t * dec)
    s += fft_filter(rng.normal(0, 1, n).astype(np.float32), lo=3000) * np.exp(-t * 60) * 0.5
    add(s * 0.35, t0, gain, 0.15, 0.6)


def boom(t0, gain=1.0):
    """cinematic impact: sub drop + distorted body + noise crack."""
    n = int(4.0 * SR)
    t = tt(n)
    f = 30 + 90 * np.exp(-t * 9)
    sub = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 1.1)
    crack = fft_filter(rng.normal(0, 1, n).astype(np.float32), lo=400, hi=12000) * np.exp(-t * 9)
    body = np.tanh(np.sin(2 * np.pi * np.cumsum(55 + 40 * np.exp(-t * 14)) / SR) * 3) * np.exp(-t * 3.5) * 0.5
    add((sub * 1.1 + body).astype(np.float32), t0, gain, 0, 0.25)
    add(crack * 0.55, t0, gain, -0.25, 0.9)


def braam(t0, dur, gain=1.0, notes=(38, 45, 50)):
    """massive brass-like low chord (detuned saw stack, opening filter)."""
    n = int(dur * SR)
    sig = np.zeros(n, np.float32)
    for m in notes:
        for dc in (-9, 0, 8):
            sig += saw(hz(m), n, 30, dc, rng.uniform(0, 6))
    sig = sweep_filter(sig / 9, 2600, 260, q=1.2)
    e = env_adsr(n, 0.02, 0.6, 0.55, dur * 0.6)
    add(np.tanh(sig * e * 2.2) * 0.8, t0, gain, 0, 0.5)


def pad(t0, dur, notes, gain=1.0):
    n = int(dur * SR)
    sig = np.zeros(n, np.float32)
    for m in notes:
        for dc in (-7, 7):
            sig += saw(hz(m), n, 18, dc, rng.uniform(0, 6))
    sig = fft_filter(sig, lo=90, hi=1400) / (len(notes) * 2)
    e = env_adsr(n, 0.5, 0.2, 0.9, 0.6)
    add(sig * e, t0, gain * 0.9, -0.3, 0.7)
    add(np.roll(sig, 400) * e, t0, gain * 0.9, 0.3, 0.7)


def pluck(t0, m, gain=1.0, cutoff=2500):
    n = int(0.22 * SR)
    t = tt(n)
    s = saw(hz(m), n, 24, 0) + saw(hz(m), n, 24, 10) * 0.6
    s = fft_filter(s, lo=80, hi=cutoff) * np.exp(-t * 18)
    add(s.astype(np.float32), t0, gain, 0.25 * np.sin(t0 * 3), 0.25)


def whoosh(tc, kind, gain=1.0):
    if kind == "whip":
        n = int(0.42 * SR)
        nz = rng.normal(0, 1, n).astype(np.float32)
        s = sweep_filter(nz, 400, 6000, q=2.5, bandpass=True)
        e = np.sin(np.linspace(0, np.pi, n)) ** 3
        add(s * e * 1.4, tc - 0.28, gain, -0.6, 0.2)
        add(s[::-1] * e * 0.8, tc - 0.28, gain, 0.6, 0.2)
    elif kind == "zoom":
        n = int(0.55 * SR)
        nz = rng.normal(0, 1, n).astype(np.float32)
        s = sweep_filter(nz, 200, 9000, q=1.8, bandpass=True)
        e = np.linspace(0, 1, n) ** 3
        add(s * e * 1.5, tc - 0.55, gain, 0, 0.3)
        tone = np.sin(2 * np.pi * np.cumsum(np.geomspace(120, 900, n)) / SR) * e * 0.25
        add(tone.astype(np.float32), tc - 0.55, gain, 0, 0.3)
    elif kind == "flash":
        n = int(0.9 * SR)
        t = tt(n)
        s = np.zeros(n, np.float32)
        for f in (1760, 2217, 2637, 3520):
            s += np.sin(2 * np.pi * f * t + rng.uniform(0, 6))
        s *= np.linspace(0, 1, n) ** 4 * 0.12
        nz = fft_filter(rng.normal(0, 1, n).astype(np.float32), lo=5000) * np.linspace(0, 1, n) ** 5 * 0.5
        add(s + nz, tc - 0.9, gain, 0, 0.8)


def riser(t0, t1, gain=1.0):
    n = int((t1 - t0) * SR)
    nz = rng.normal(0, 1, n).astype(np.float32)
    s = sweep_filter(nz, 150, 8000, q=1.5, bandpass=True)
    e = np.linspace(0, 1, n) ** 2.5
    tone = np.zeros(n, np.float32)
    for base in (hz(50), hz(57)):
        f = np.geomspace(base, base * 4, n)
        tone += np.sin(2 * np.pi * np.cumsum(f) / SR)
    add((s * 0.9 + tone * 0.12) * e, t0, gain, 0, 0.5)


def sub_drone(t0, t1, m=26, gain=1.0):
    n = int((t1 - t0) * SR)
    t = tt(n)
    s = np.sin(2 * np.pi * hz(m) * t) + 0.35 * np.sin(2 * np.pi * hz(m + 12) * t + 0.5)
    e = env_adsr(n, 1.2, 0.1, 1, 0.8) * (0.85 + 0.15 * np.sin(2 * np.pi * 0.5 * t))
    add((s * e).astype(np.float32), t0, gain, 0, 0)


# ------------------------------------------------------------------ arrangement
# intro 0-2
sub_drone(0.0, 2.05, 26, 0.35)
pad(0.0, 2.1, [62, 65, 69, 74], 0.25)
riser(0.2, 2.0, 0.55)
whoosh(2.0, "zoom", 0.7)
for n in range(9):  # PRECISION letters
    tick(0.35 + n * 0.05, 0.12, 2600 + n * 90)
for k in range(4):  # HUD bleeps
    tick(0.15 + k * 0.12, 0.08, 5200)

# progression: Dm  Bb  F  C  (2 s each from 2.0)
CHORDS = [[50, 57, 62, 65], [46, 53, 58, 62], [41, 53, 57, 60], [48, 55, 60, 64]]
ROOTS = [38, 34, 41, 36]
BASS_OST = [0, 0, 12, 0, 0, 7, 0, 12]
for bar in range(8):
    t0 = 2.0 + bar * 2.0
    if t0 >= 18.0:
        break
    c = CHORDS[bar % 4]
    pad(t0, 2.05, c, 0.35 if t0 < 4 else 0.45)
    sub_drone(t0, t0 + 2.0, ROOTS[bar % 4] - 12, 0.32)

# pulse ostinato (16ths) 2.0 -> 17.85, muted for the slow-mo drop 10.35-11.0
for i in range(int((17.85 - 2.0) / (BEAT / 4))):
    t0 = 2.0 + i * BEAT / 4
    if 10.35 <= t0 < 11.0:
        continue
    bar = int((t0 - 2.0) // 2.0) % 4
    root = ROOTS[bar] + 12
    m = root + BASS_OST[i % 8]
    intensity = 0.25 if t0 < 4.0 else (0.38 if t0 < 12 else 0.45)
    cutoff = 900 + 3200 * ((t0 - 2.0) % 2.0) / 2.0
    pluck(t0, m, intensity * (1.0 if i % 4 == 0 else 0.7), cutoff)

# drums
for b in range(int((18.0 - 2.0) / BEAT)):
    t0 = 2.0 + b * BEAT
    if 10.35 <= t0 < 10.5 or 17.85 <= t0:
        continue
    if t0 < 4.0:
        if b % 2 == 0:
            kick(0.5, t0)
        continue
    if 10.5 <= t0 < 12.0:  # half time, heavy
        if (t0 - 10.5) % 1.0 == 0:
            taiko(t0, 0.9, 60)
        continue
    kick(0.85, t0)
    if b % 2 == 1:
        snare(t0, 0.55)
    if b % 4 == 3:
        taiko(t0 + BEAT / 2, 0.55, 85)
    for h in range(2):
        hat(t0 + h * BEAT / 2 + BEAT / 4, 0.12 if h else 0.09)

# builds
riser(9.3, 10.35, 0.6)
for i in range(16):
    snare(9.5 + i * (0.85 / 16) * (1 - i / 40), 0.12 + 0.3 * i / 16)
riser(15.6, 17.85, 0.75)
for i in range(24):
    tt0 = 16.3 + 1.5 * (1 - (1 - i / 24) ** 1.4)
    snare(tt0, 0.1 + 0.35 * i / 24)
    if i % 3 == 0:
        taiko(tt0, 0.25 + 0.4 * i / 24, 75 + i * 2)

# cut sound design
for c in CUTS:
    k = CUT_TYPE[c]
    if k == "impact":
        boom(c, 1.0 if c != 18.0 else 1.25)
        whoosh(c, "zoom", 0.6)
    else:
        whoosh(c, k, 0.8)
metal_clang(5.5, 0.6, 196)
metal_clang(13.5, 0.6, 233)
braam(2.0, 2.0, 0.55)
braam(10.5, 1.5, 0.75)
braam(18.0, 3.8, 1.0, notes=(26, 38, 45, 50))
metal_clang(18.0, 0.9, 147)
for n in range(10):  # ENGINEERED letters
    tick(10.6 + n * 0.04, 0.1, 2400 + n * 120)
for n in range(6):  # ORCHID letters
    tick(18.2 + n * 0.06, 0.15, 1800 + n * 140)
for n in range(11):  # SPARE PARTS
    tick(18.75 + n * 0.035, 0.07, 4200)
pad(18.0, 4.0, [50, 57, 62, 65, 69], 0.5)
sub_drone(18.0, 22.0, 26, 0.4)
whoosh(18.0, "flash", 0.6)

# ------------------------------------------------------------------ sidechain + reverb + master
kick_times = np.array([2.0 + b * BEAT for b in range(int(16 / BEAT))])
duck = np.ones(N, np.float32)
td = tt(int(0.3 * SR))
shape = 1 - 0.45 * np.exp(-td * 14)
for k in kick_times:
    if 4.0 <= k < 17.85 and not (10.35 <= k < 12.0):
        i = int(k * SR)
        duck[i:i + len(shape)] = np.minimum(duck[i:i + len(shape)], shape[: N - i])


def reverb(x, seconds=2.8, seed=0):
    r = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = tt(n)
    ir = r.normal(0, 1, n).astype(np.float32) * np.exp(-t * 6.9 / seconds)
    ir = fft_filter(ir, lo=200, hi=6500)
    ir[: int(0.012 * SR)] = 0  # pre-delay
    m = len(x) + n
    y = np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[: len(x)]
    return (y / np.sqrt(np.sum(ir ** 2))).astype(np.float32)


wl = reverb(REV[0], seed=1) * 0.35
wr = reverb(REV[1], seed=2) * 0.35
mix = np.stack([L * duck + wl, R * duck + wr])
# gentle master: high-pass rumble, glue saturation, fades
mix = np.stack([fft_filter(ch, lo=28) for ch in mix])
mix /= np.max(np.abs(mix)) + 1e-9
mix = np.tanh(mix * 1.6) / np.tanh(1.6)
fade = np.ones(N, np.float32)
fade[-int(0.6 * SR):] = np.linspace(1, 0, int(0.6 * SR)) ** 2
fade[: int(0.01 * SR)] = np.linspace(0, 1, int(0.01 * SR))
mix *= fade
mix = mix / np.max(np.abs(mix)) * 0.89

out = sys.argv[1]
with wave.open(out, "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype(np.int16).tobytes())
print("wrote", out)
