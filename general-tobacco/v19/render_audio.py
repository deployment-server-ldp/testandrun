"""Score for v19 "RIPPLE & ECHO": 120 BPM cinematic bossa nova in D major (Dmaj9 - Bm9 - Em9 - A7sus4, one chord a
bar). Nylon-style Karplus-Strong guitar comping in the bossa pattern with the thumb bass on root and fifth, a soft
upright-style bass, rim-click clave, 16th shaker, brushed hats, soft kick on 1 and 3, Rhodes, a felt-piano melody and
string pads in the fuller parts. It builds: guitar + bass + shaker -> clave + kick -> full with the melody and
strings. Every ripple / echo transition is centred on a bar downbeat: a rising guitar strum as the pickup, then a soft
crash + sub hit + string chord with the chord change; hard cuts get a high piano note. No whooshes, no risers.
Logo: held Dmaj9 with a piano arpeggio.  usage: python3 render_audio.py OUT.wav"""
import math
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

import edit as E

SR = 48000
N = int(E.TOTAL * SR)
B = E.BEAT
rng = np.random.default_rng(1919)


def buf():
    return np.zeros((N, 2))


def tt(d):
    return np.arange(int(d * SR)) / SR


def lp(x, f, o=2):
    return sosfilt(butter(o, f, "low", fs=SR, output="sos"), x, axis=0)


def hp(x, f, o=2):
    return sosfilt(butter(o, f, "high", fs=SR, output="sos"), x, axis=0)


def bp(x, a, b, o=2):
    return sosfilt(butter(o, [a, b], "band", fs=SR, output="sos"), x, axis=0)


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def place(dst, sig, t, g=1.0, pan=0.0):
    if sig.ndim == 1:
        sig = np.stack([sig * np.cos((pan + 1) * np.pi / 4), sig * np.sin((pan + 1) * np.pi / 4)], 1) * 1.414
    i = int(round(t * SR))
    if i >= N or i + len(sig) <= 0:
        return
    if i < 0:
        sig, i = sig[-i:], 0
    j = min(N, i + len(sig))
    dst[i:j] += sig[: j - i] * g


def reverb(x, decay=2.0, wet=0.25):
    n = int(decay * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal((n, 2)) * np.exp(-t * 6.9 / decay)[:, None]
    ir = lp(ir, 7000)
    ir /= np.sqrt((ir ** 2).sum(0))
    y = np.stack([fftconvolve(x[:, c], ir[:, c])[: len(x)] for c in range(2)], 1)
    return x * (1 - wet) + y * wet


def saw(f, t, ph=0.0):
    p = (np.cumsum(np.broadcast_to(f, t.shape)) / SR + ph) % 1
    return 2 * p - 1


def env(t, a, d):
    return np.clip(t / a, 0, 1) * np.clip((d - t) / 0.05, 0, 1)


# ---------------------------------------------------------------- instruments

def kick(g=1.0):
    t = tt(0.45)
    f = 45 + 110 * np.exp(-t * 32)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 7.5)
    s += np.exp(-t * 400) * 0.35 * rng.standard_normal(len(t))
    return np.tanh(s * 1.4) * g


def clap(g=1.0):
    t = tt(0.3)
    n = rng.standard_normal(len(t))
    e = np.zeros_like(t)
    for o in (0.0, 0.011, 0.022):
        e += (t >= o) * np.exp(-np.clip(t - o, 0, None) * (55 if o < 0.02 else 16))
    return bp(n * e, 900, 3200) * 1.6 * g


def hat(open_=False, g=1.0):
    t = tt(0.25 if open_ else 0.06)
    return hp(rng.standard_normal(len(t)), 7500) * np.exp(-t * (14 if open_ else 70)) * 0.5 * g


def crash(g=1.0):
    t = tt(2.2)
    s = hp(rng.standard_normal(len(t)), 4500) * np.exp(-t * 2.2)
    s += hp(np.sin(2 * np.pi * 3170 * t) * np.sin(2 * np.pi * 4630 * t), 3000) * np.exp(-t * 3) * 0.3
    return s * 0.35 * g


def sub(d=1.6, m=33):
    t = tt(d)
    f = mtof(m) * (1 + 0.6 * np.exp(-t * 10))
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 2.2) * np.clip(t / 0.004, 0, 1)


def supersaw(ms, d, cut=2400, att=0.01):
    t = tt(d)
    s = np.zeros((len(t), 2))
    for m in ms:
        for k, det in enumerate((-0.11, -0.05, 0.0, 0.05, 0.11)):
            v = saw(mtof(m + det), t, ph=rng.random())
            pan = (k - 2) * 0.35
            s[:, 0] += v * (1 - pan) * 0.5
            s[:, 1] += v * (1 + pan) * 0.5
    s = lp(s, cut, 2)
    return s * env(t, att, d)[:, None] / (len(ms) * 3)


def pluck(m, d=0.35, bright=3500, g=1.0):
    t = tt(d)
    v = saw(mtof(m), t) * 0.6 + saw(mtof(m) * 1.004, t) * 0.4
    # one-pole sweep emulation: mix bright and dark versions by decaying envelope
    e = np.exp(-t * 14)
    v = lp(v, 600) * (1 - e) + lp(v, bright) * e
    return v * np.exp(-t * 6) * np.clip(t / 0.002, 0, 1) * g


def keys(m, d=2.5, vel=0.8):
    """Soft felt piano: a few decaying partials with a hammer thump."""
    t = tt(d)
    f = mtof(m)
    s = sum(np.sin(2 * np.pi * f * k * (1 + 0.0004 * k * k) * t) * np.exp(-t * (1.2 + 0.9 * k)) / k for k in range(1, 6))
    s += lp(rng.standard_normal(len(t)), 900) * np.exp(-t * 60) * 0.2
    return s * vel * 0.35 * np.clip(t / 0.003, 0, 1)


def pad(ms, d, cut=900):
    t = tt(d)
    s = supersaw(ms, d, cut, att=1.2)
    return s * np.clip((d - t) / 1.0, 0, 1)[:, None]


def bass_note(m, d):
    t = tt(d)
    v = np.sin(2 * np.pi * mtof(m) * t) + 0.35 * lp(saw(mtof(m), t), 400)
    return v * env(t, 0.004, d) * np.exp(-t * 2)


def impact(g=1.0):
    t = tt(3.0)
    s = sub(3.0, 28) * 1.2
    body = lp(rng.standard_normal(len(t)), 300) * np.exp(-t * 9) * 0.8
    return np.tanh((s + body) * 1.3) * g


def ks(freq, d, damp=0.996, bright=0.5):
    """Karplus-Strong plucked string."""
    n = int(d * SR)
    p = max(2, int(SR / freq))
    out = np.zeros(n)
    noise = rng.uniform(-1, 1, p)
    noise = lp(noise, 1500 + 5000 * bright, 1)
    buf_ = noise.copy()
    for i in range(0, n, p):
        seg = buf_[: min(p, n - i)]
        out[i:i + len(seg)] = seg
        buf_ = damp * 0.5 * (buf_ + np.roll(buf_, -1))
    return out




def mguitar(m, g=1.0):
    """palm-muted pluck"""
    s = ks(mtof(m), 0.22, 0.95, 0.35)
    t = tt(0.22)
    return lp(s, 2200) * np.exp(-t * 14) * g * 0.8


def strum(ms, d=1.6, g=1.0, down=True):
    out = np.zeros((int(d * SR), 2))
    seq = ms if down else ms[::-1]
    for k, m in enumerate(seq):
        s = ks(mtof(m), d - k * 0.012, 0.9985, 0.6)
        pan = -0.4 + 0.8 * k / max(1, len(seq) - 1)
        i = int(k * 0.012 * SR)
        out[i:i + len(s), 0] += s * (1 - pan) * 0.5
        out[i:i + len(s), 1] += s * (1 + pan) * 0.5
    return out * g * 0.5


def snare(g=1.0):
    t = tt(0.35)
    body = np.sin(2 * np.pi * 190 * t) * np.exp(-t * 25) * 0.6
    n = bp(rng.standard_normal(len(t)), 1800, 8000) * np.exp(-t * 14)
    return (body + n * 0.9) * g * 0.7


def tom(m=45, g=1.0):
    t = tt(0.6)
    f = mtof(m) * (1 + 0.5 * np.exp(-t * 20))
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 7) + lp(rng.standard_normal(len(t)), 900) * np.exp(-t * 40) * 0.3) * g





# ---------------------------------------------------------------- v8 instruments

def rhodes(m, d=1.2, vel=0.8):
    """FM electric piano: 1:1 modulator with fast-decaying index + bell partial, slight tremolo."""
    t = tt(d)
    f = mtof(m)
    idx = 1.8 * np.exp(-t * 7) + 0.25
    s = np.sin(2 * np.pi * f * t + idx * np.sin(2 * np.pi * f * t))
    s += 0.18 * np.sin(2 * np.pi * f * 14 * t) * np.exp(-t * 30)
    s *= 1 + 0.12 * np.sin(2 * np.pi * 5.2 * t)
    return s * np.exp(-t * 1.6) * np.clip(t / 0.002, 0, 1) * np.clip((d - t) / 0.04, 0, 1) * vel * 0.3


def brass(ms, d=0.35, g=1.0, fall=0.0):
    """Synth-brass section stab: detuned saws per note, bright filter blip, optional pitch fall."""
    t = tt(d)
    out = np.zeros((len(t), 2))
    for k, m in enumerate(ms):
        for j, det in enumerate((-0.08, 0.0, 0.08)):
            f = mtof(m + det) * (1 - fall * np.clip((t - d * 0.35) / (d * 0.65), 0, 1) ** 2)
            v = saw(f, t, rng.random())
            pan = ((k + j) % 3 - 1) * 0.5
            out[:, 0] += v * (1 - pan) * 0.5
            out[:, 1] += v * (1 + pan) * 0.5
    e = np.exp(-t * 9)
    out = lp(out, 900) * (1 - e[:, None]) + lp(out, 5200) * e[:, None]
    amp = np.clip(t / 0.012, 0, 1) * np.clip((d - t) / 0.06, 0, 1) * (0.75 + 0.25 * np.exp(-t * 6))
    return out * amp[:, None] * g / (len(ms) * 2.2)


def dbass(m, d, g=1.0):
    """Disco octave bass: saw + sine, plucky filter."""
    t = tt(d)
    v = 0.6 * saw(mtof(m), t) + 0.8 * np.sin(2 * np.pi * mtof(m) * t)
    e = np.exp(-t * 18)
    v = lp(v, 300) * (1 - e) + lp(v, 1800) * e
    return v * env(t, 0.003, d) * g


def chop(ms, g=1.0, d=0.09):
    """Muted funk guitar chop: short KS chord."""
    n = int(d * SR)
    out = np.zeros(n)
    for k, m in enumerate(ms):
        s = ks(mtof(m), d, 0.97, 0.7)
        i = int(k * 0.004 * SR)
        out[i:] += s[: n - i]
    t = tt(d)
    return bp(out, 500, 5000) * np.exp(-t * 30) * g * 0.6


def shaker(g=1.0):
    t = tt(0.07)
    return bp(rng.standard_normal(len(t)), 5000, 11000) * np.clip(t / 0.012, 0, 1) * np.exp(-t * 55) * 0.35 * g



# ---------------------------------------------------------------- v11 rev 2 instruments

def piano(m, d=3.0, vel=0.7):
    """grand-ish piano: inharmonic partials, two detuned strings per partial, velocity-dependent brightness"""
    t = tt(d)
    f = mtof(m)
    Bk = 0.00035
    s = np.zeros((len(t), 2))
    nk = 12 if f < 600 else 7
    for k in range(1, nk + 1):
        fk = f * k * math.sqrt(1 + Bk * k * k)
        if fk > 16000:
            break
        amp = (1.0 / k ** (1.6 - 0.7 * vel)) * np.exp(-t * (0.7 + 0.45 * k) * (f / 260) ** 0.35)
        ph = rng.random() * 6.28
        a = np.sin(2 * np.pi * fk * t + ph)
        b = np.sin(2 * np.pi * fk * 1.0007 * t + ph * 0.7)
        s[:, 0] += amp * (a * 0.6 + b * 0.4)
        s[:, 1] += amp * (a * 0.4 + b * 0.6)
    ham = lp(rng.standard_normal(len(t)), 1200 + 2000 * vel) * np.exp(-t * 90) * 0.12
    s += ham[:, None]
    rel = np.clip((d - t) / 0.25, 0, 1)
    pan = clamp_((m - 64) / 40.0)
    s[:, 0] *= 1 - pan * 0.5
    s[:, 1] *= 1 + pan * 0.5
    return s * (vel * 0.28) * np.clip(t / 0.002, 0, 1)[:, None] * rel[:, None]


def clamp_(x, a=-1.0, b=1.0):
    return max(a, min(b, x))


def strings(ms, d, g=1.0, att=0.7, cut=2600):
    """string ensemble: 6 detuned saws per note, slow vibrato, soft attack and release, wide stereo"""
    t = tt(d)
    s = np.zeros((len(t), 2))
    for m in ms:
        for k in range(6):
            det = (k - 2.5) * 0.045
            vib = 1 + 0.0035 * np.sin(2 * np.pi * (4.6 + 0.3 * k) * t + rng.random() * 6)
            fr = mtof(m + det) * vib
            ph = (np.cumsum(fr) / SR + rng.random()) % 1
            v = 2 * ph - 1
            pan = (k - 2.5) / 2.5 * 0.8
            s[:, 0] += v * (1 - pan) * 0.5
            s[:, 1] += v * (1 + pan) * 0.5
    s = hp(lp(s, cut, 2), 140, 1)
    e = np.clip(t / att, 0, 1) ** 1.5 * np.clip((d - t) / 0.9, 0, 1)
    return s * e[:, None] * g * 0.11 / max(1, len(ms)) ** 0.5


def warm_bass(m, d, g=1.0):
    t = tt(d)
    f = mtof(m)
    v = np.sin(2 * np.pi * f * t) + 0.25 * np.sin(4 * np.pi * f * t) + 0.08 * np.sin(6 * np.pi * f * t)
    return v * np.clip(t / 0.03, 0, 1) * np.clip((d - t) / 0.3, 0, 1) * np.exp(-t * 0.25) * g * 0.45


def felt_kick(g=1.0):
    return lp(kick(1.0), 2500) * g * 0.8


def soft_clap(g=1.0):
    return lp(clap(1.0), 5000) * g * 0.55


def boom(g=1.0):
    """low cinematic hit: sub drop + dark body + a distant tail (no noise sweep)"""
    t = tt(2.0)
    f = 62 * np.exp(-t * 2.0) + 38
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 3.2)
    body = lp(rng.standard_normal(len(t)), 180) * np.exp(-t * 10) * 1.2
    th = tom(38, 0.6)
    s[: len(th)] += th * 0.5
    return np.tanh((s + body) * 1.2) * g * 0.8


def soft_cym(g=1.0):
    return lp(crash(1.0), 9000) * g * 0.7


# ---------------------------------------------------------------- v12 instruments

def marimba(m, d=0.9, g=1.0):
    """wooden bar: fundamental + 4th harmonic (fast decay) + a soft mallet click"""
    t = tt(d)
    f = mtof(m)
    s = np.sin(2 * np.pi * f * t) * np.exp(-t * 5.5) + 0.35 * np.sin(2 * np.pi * f * 3.93 * t) * np.exp(-t * 22)
    s += lp(rng.standard_normal(len(t)), 3000) * np.exp(-t * 300) * 0.15
    return s * np.clip(t / 0.002, 0, 1) * g * 0.45


def house_bass(m, d, g=1.0):
    t = tt(d)
    f = mtof(m)
    e = np.exp(-t * 18)
    sw = saw(f, t)
    v = np.sin(2 * np.pi * f * t) + 0.3 * (lp(sw, 1400) * e + lp(sw, 500) * (1 - e))   # quick filter pluck
    return v * np.clip(t / 0.004, 0, 1) * np.clip((d - t) / 0.03, 0, 1) * np.exp(-t * 1.5) * g * 0.55


def house_kick(g=1.0):
    t = tt(0.4)
    f = 48 + 95 * np.exp(-t * 38)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 8)
    s += hp(rng.standard_normal(len(t)), 3000) * np.exp(-t * 250) * 0.08
    return np.tanh(s * 1.5) * g * 0.9


def soft_crash(g=1.0):
    return lp(crash(1.0), 10000) * g * 0.8


def sub_hit(g=1.0, m=28):
    t = tt(1.4)
    f = mtof(m) * (1 + 0.8 * np.exp(-t * 14))
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 3.0) * np.clip(t / 0.003, 0, 1) * g


# ---------------------------------------------------------------- v19 instruments

def nylon(ms, d=0.5, g=1.0):
    """short nylon-guitar chord: Karplus-Strong strings, near-simultaneous, warm"""
    out = np.zeros((int(d * SR), 2))
    for k, m in enumerate(ms):
        s = ks(mtof(m), d, 0.997, 0.35)
        s = lp(s, 3200) * np.exp(-tt(d) * 3.5)
        pan = -0.3 + 0.6 * k / max(1, len(ms) - 1)
        i = int(k * 0.004 * SR)
        s = s[: len(out) - i]
        out[i:i + len(s), 0] += s * (1 - pan) * 0.5
        out[i:i + len(s), 1] += s * (1 + pan) * 0.5
    return out * g * 0.6


def thumb(m, d=0.6, g=1.0):
    s = ks(mtof(m), d, 0.998, 0.25)
    return lp(s, 900) * np.exp(-tt(d) * 3.0) * g


def rim(g=1.0):
    t = tt(0.06)
    x = np.sin(2 * np.pi * 1700 * t) * np.exp(-t * 90) + 0.6 * rng.uniform(-1, 1, len(t)) * np.exp(-t * 160)
    return bp(x, 900, 5000, 2) * g * 0.6


def upright(m, d=0.45, g=1.0):
    t = tt(d)
    f = mtof(m)
    x = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(4 * np.pi * f * t) * np.exp(-t * 9)
    e = (1 - np.exp(-t / 0.004)) * np.exp(-t * 4.2) * np.clip((d - t) / 0.04, 0, 1)
    return lp(x * e, 1200) * g


# ---------------------------------------------------------------- arrangement

CH = {"Dmaj9": (54, 57, 61, 64), "Bm9": (50, 54, 57, 61), "Em9": (55, 59, 62, 66), "A7sus4": (55, 59, 62, 64)}
ROOT = {"Dmaj9": 38, "Bm9": 35, "Em9": 40, "A7sus4": 33}
PROG = ["Dmaj9", "Bm9", "Em9", "A7sus4"]
COMP = (0, 3, 6, 10, 12)                                # bossa guitar hits, in 16ths
CLAVE = (0, 3, 6, 10, 13)                               # rim clave (2 bars: 3 + 2)
MEL = [(0, 78), (3, 76), (6, 73), (8, 74), (11, 71), (14, 69)]
OFF = B
S16 = B / 4
LOGO_BAR = int(round((E.LOGO_HIT - OFF) / (4 * B)))


def bar_t(b):
    return OFF + 4 * b * B


def level(b):
    if b < 2:
        return 1
    if b < 4:
        return 2
    return 3


def build():
    pads, keys_, bass_, drums, fx = buf(), buf(), buf(), buf(), buf()
    place(keys_, strum(list(CH["Dmaj9"]), 1.2, 0.6, down=False), 0.0, pan=0.0)   # pickup into the first downbeat
    for b in range(LOGO_BAR):
        L = level(b)
        t0 = bar_t(b)
        ch = PROG[b % 4]
        v = CH[ch]
        r = ROOT[ch]
        for st in COMP:
            place(keys_, nylon(list(v), 0.5, 0.9 if st == 0 else 0.75), t0 + st * S16)
        for st, m in ((0, r + 12), (6, r + 19), (8, r + 12), (14, r + 19)):
            place(bass_, thumb(m, 0.55, 0.9), t0 + st * S16)
            place(bass_, upright(m, 0.4, 0.5), t0 + st * S16)
        for j in range(16):
            place(drums, shaker(0.45 if j % 2 else 0.62), t0 + j * S16, pan=-0.3)
        for j in range(4):
            place(drums, hat(False, 0.3), t0 + (j + 0.5) * B, pan=0.35)
        if L >= 2:
            for st in (CLAVE if b % 2 == 0 else (2, 6, 10)):
                place(drums, rim(0.8), t0 + st * S16, pan=0.2)
            for j in (0, 2):
                place(drums, felt_kick(0.75), t0 + j * B)
        if L >= 3:
            sh = {"Dmaj9": 0, "Bm9": -3, "Em9": -2, "A7sus4": -2}[ch]
            for st, m in MEL:
                place(keys_, piano(m + sh, 1.3, 0.5), t0 + st * S16, pan=0.25)
            place(pads, strings(list(v), 4 * B + 0.3, 0.55, att=0.5), t0)
        else:
            place(keys_, rhodes(v[-1] + 12, 1.6, 0.3), t0, pan=0.3)
    # transitions on their downbeats
    for s in E.SHOTS:
        kind = s["tin"]
        if kind in ("ripple", "echo"):
            mid = s["t0"] + E.TDUR[kind] / 2 / E.FPS
            b = int(round((mid - OFF) / (4 * B)))
            ch = PROG[b % 4]
            v = CH[ch]
            place(keys_, strum([m + 12 for m in v] + [v[0] + 24], 0.6, 0.55, down=False), mid - B / 2)
            place(drums, lp(crash(0.9), 8000) * 0.6, mid, pan=0.15)
            place(fx, sub_hit(0.7, ROOT[ch]), mid)
            place(pads, strings([m + 12 for m in v], 1.4, 1.0, att=0.03), mid)
        elif kind == "cut" and s["t0"] > 0:
            b = int((s["t0"] - OFF) // (4 * B))
            v = CH[PROG[max(0, b) % 4]]
            place(keys_, piano(v[-1] + 24, 1.0, 0.45), s["t0"], pan=0.3)
    # logo: held Dmaj9
    tL = bar_t(LOGO_BAR)
    tail = E.TOTAL - tL + 0.5
    v = CH["Dmaj9"]
    place(fx, impact(0.45), tL)
    place(drums, felt_kick(1.0), tL)
    place(drums, lp(crash(0.9), 8000), tL)
    place(keys_, strum(list(v) + [69, 73], 3.0, 0.8, down=True), tL)
    place(pads, strings(list(v), tail, 1.0, att=0.05), tL)
    place(bass_, upright(38 + 12, 1.5, 1.0), tL)
    for k_, m in enumerate((66, 69, 73, 76, 78, 81)):
        place(keys_, piano(m + 12, 2.5, 0.45), tL + 1.0 + k_ * B / 4)
    return pads, keys_, bass_, drums, fx


def main():
    pads, keys_, bass_, drums, fx = build()
    pads = reverb(pads, 2.6, 0.3)
    keys_ = reverb(keys_, 1.8, 0.24)
    drums = reverb(drums, 0.8, 0.12)
    fx = reverb(fx, 2.2, 0.2)
    t = np.arange(N) / SR
    mix = pads * 0.7 + keys_ * 1.1 + bass_ * 0.35 + drums * 0.9 + fx * 0.22
    mix = hp(mix, 38, 3)
    mix = mix - 0.3 * bp(mix, 140, 340, 2)
    mix = mix + 0.4 * hp(mix, 3500, 2)
    mix *= np.clip((E.TOTAL - t) / 1.0, 0, 1)[:, None]
    mix /= np.abs(mix).max()
    mix = np.tanh(mix * 1.25) / np.tanh(1.25) * 0.9
    wavfile.write(sys.argv[1], SR, mix.astype(np.float32))
    print("wrote", sys.argv[1], round(E.TOTAL, 2), "logo bar", LOGO_BAR)


if __name__ == "__main__":
    main()
