"""Score for v16 "FOCUS & STACK": liquid drum & bass at 180 BPM (double time over the 90 BPM edit grid), F minor
(Fm9 - Dbmaj7 - Ebadd9 - Cm7, one chord a bar). Two-step breakbeat (kick, snare, ghost snares, 8th hats, 16th
shaker), deep sub with a soft filtered reese on top, warm pads, Rhodes chords and a felt-piano melody. It builds in
steps (pads + piano + hats -> half-time drums + sub -> full break + reese -> the fullest part under the 8,000 / MIN
counter -> logo). Every focus / stack transition is centred on a bar downbeat and lands with the chord change:
crash + sub drop + string hit, after a half-beat snare-roll pickup; hard cuts fall on beats with a Rhodes note.
No whooshes, no risers. Logo: held Fm9 on an impact.
usage: python3 render_audio.py OUT.wav"""
import math
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

import edit as E

SR = 48000
N = int(E.TOTAL * SR)
B = E.BEAT
rng = np.random.default_rng(1616)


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


# ---------------------------------------------------------------- arrangement

CH = {"Fm9": (53, 56, 60, 63, 67), "Dbmaj7": (49, 53, 56, 60), "Ebadd9": (51, 55, 58, 65), "Cm7": (48, 51, 55, 58)}
ROOT = {"Fm9": 41, "Dbmaj7": 37, "Ebadd9": 39, "Cm7": 36}
PROG = ["Fm9", "Dbmaj7", "Ebadd9", "Cm7"]
MEL = [(0, 72), (3, 75), (6, 77), (10, 75), (12, 72), (14, 70)]   # piano melody over one drum bar, in 16ths
OFF = B
D = B / 2                                              # one drum beat (180 BPM)
S16 = D / 4
LOGO_BAR = int(round((E.LOGO_HIT - OFF) / (4 * B)))


def bar_t(b):                                          # edit bar = 2 drum bars
    return OFF + 4 * b * B


def level(b):
    if b < 2:
        return 0
    if b < 5:
        return 1
    if b < 8:
        return 2
    if b < 11:
        return 3
    return 2


def build():
    pads, keys_, bass_, drums, fx = buf(), buf(), buf(), buf(), buf()
    place(keys_, rhodes(72, 1.2, 0.5), 0.0, pan=0.2)
    for b in range(LOGO_BAR):
        L = level(b)
        for half in range(2):                          # two drum bars per edit bar
            t0 = bar_t(b) + half * 4 * D
            ch = PROG[(2 * b + half) % 4]
            v = CH[ch]
            place(pads, strings(list(v), 4 * D + 0.4, 0.75 if L < 3 else 0.95, att=0.35), t0)
            # Rhodes chords on the 'and' of 1 and on 3
            for pos in (0.5, 2.0, 3.5):
                for m in v[1:]:
                    place(keys_, rhodes(m, 0.6, 0.38), t0 + pos * D, pan=-0.2)
            # piano melody (from level 1; transposed to the chord)
            if L >= 1:
                sh = {"Fm9": 0, "Dbmaj7": -4, "Ebadd9": -2, "Cm7": -5}[ch]
                for st, m in MEL:
                    place(keys_, piano(m + sh + (12 if L == 3 else 0), 1.2, 0.5), t0 + st * S16, pan=0.25)
            # drums
            for j in range(8):
                place(drums, hat(False, (0.7 if j % 2 else 1.0) * (0.6 if L == 0 else 1.0)), t0 + j * D / 2, pan=0.3)
            if L >= 1:
                place(drums, kick(1.0), t0)
                place(drums, snare(0.9), t0 + 2 * D)                  # half-time
                if L >= 2:
                    place(drums, kick(0.85), t0 + 2.5 * D)
                    place(drums, snare(0.95), t0 + 1 * D)
                    place(drums, snare(0.95), t0 + 3 * D)
                    for gs in (7, 9, 15):
                        place(drums, snare(0.18), t0 + gs * S16, pan=0.1)
                    for j in range(16):
                        place(drums, shaker(0.5 if j % 2 else 0.7), t0 + j * S16, pan=-0.3)
            # bass
            if L >= 1:
                place(bass_, warm_bass(ROOT[ch], 2.4 * D, 1.0), t0)
                place(bass_, warm_bass(ROOT[ch], 1.4 * D, 0.8), t0 + 2.5 * D)
            if L >= 2:
                place(bass_, supersaw([ROOT[ch] + 12], 4 * D * 0.95, cut=700, att=0.02) * 0.35, t0)
    # transitions on their downbeats
    for s in E.SHOTS:
        kind = s["tin"]
        if kind in ("open", "stack", "focus"):
            mid = s["t0"] + E.TDUR[kind] / 2 / E.FPS
            b = int(round((mid - OFF) / (4 * B)))
            ch = PROG[(2 * b) % 4]
            v = CH[ch]
            if kind == "open":
                continue
            for j in range(8):                                         # half-beat snare roll
                place(drums, snare(0.25 + 0.08 * j), mid - B / 2 + j * B / 16, pan=0.1)
            place(drums, lp(crash(1.0), 10000) * 0.8, mid, pan=0.15)
            place(fx, sub(1.4, ROOT[ch] - 12), mid, 0.7)
            place(fx, boom(0.6), mid)
            place(pads, strings([m + 12 for m in v], 1.2, 1.1, att=0.02), mid)
        elif kind == "cut":
            b = int((s["t0"] - OFF) // (4 * B))
            v = CH[PROG[(2 * max(0, b)) % 4]]
            place(keys_, rhodes(v[-1] + 12, 1.0, 0.6), s["t0"], pan=0.3)
    # logo: held Fm9
    tL = bar_t(LOGO_BAR)
    tail = E.TOTAL - tL + 0.5
    v = CH["Fm9"]
    place(fx, impact(0.6), tL)
    place(drums, kick(1.1), tL)
    place(drums, lp(crash(1.0), 10000), tL)
    place(pads, strings(list(v), tail, 1.1, att=0.05), tL)
    for k_, m in enumerate((65, 68, 72, 75, 79)):
        place(keys_, piano(m + 12, 3.0, 0.5), E.LOGO_SUB + k_ * B / 4)
    place(bass_, warm_bass(41, 2.5, 1.0), tL)
    return pads, keys_, bass_, drums, fx


def main():
    pads, keys_, bass_, drums, fx = build()
    pads = reverb(pads, 3.0, 0.32)
    keys_ = reverb(keys_, 2.2, 0.28)
    drums = reverb(drums, 0.9, 0.12)
    fx = reverb(fx, 2.4, 0.2)
    t = np.arange(N) / SR
    mix = pads * 0.85 + keys_ * 1.0 + bass_ * 0.22 + drums * 0.6 + fx * 0.35
    mix = hp(mix, 35, 3)
    mix = mix - 0.2 * bp(mix, 120, 300, 2)
    mix *= np.clip((E.TOTAL - t) / 1.0, 0, 1)[:, None]
    mix /= np.abs(mix).max()
    mix = np.tanh(mix * 1.25) / np.tanh(1.25) * 0.9
    wavfile.write(sys.argv[1], SR, mix.astype(np.float32))
    print("wrote", sys.argv[1], round(E.TOTAL, 2), "logo bar", LOGO_BAR)


if __name__ == "__main__":
    main()
