"""Score for v7 "SPLIT PANEL": 140 BPM A-major driving cinematic pop-rock.
Palm-muted guitar 8ths (Karplus-Strong), strummed chords, felt piano, picked bass, live-style kit (kick, snare,
hats, toms, crash), string pad. The headline words land on piano stabs; every 3-panel flip is three staggered guitar
hits (one per panel); pushes get a tom, splits a snare flam, cuts a kick accent; logo on a big strummed chord.
No whooshes, no noise risers.  usage: python3 render_audio.py OUT.wav"""
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

import edit as E

SR = 48000
N = int(E.TOTAL * SR)
B = E.BEAT
rng = np.random.default_rng(707)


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


# ---------------------------------------------------------------- arrangement

PROG = [  # A  E  F#m  D
    (45, (57, 61, 64, 69)), (40, (56, 59, 64, 68)), (42, (54, 57, 61, 66)), (38, (54, 57, 62, 66)),
]
SHOT_T = [(s["t0"], s["tin"]) for s in E.SHOTS[1:]]
BRANDS_IN = E.SHOTS[3]["t0"]
FACTORY_IN = E.SHOTS[7]["t0"]
BREAK = E.SHOTS[-1]["t0"]
LOGO_IN, HIT = E.LOGO_IN, E.LOGO_HIT


def chord_at(t):
    return PROG[int((t / B + 1e-6) // 4) % 4]


def build():
    drums, music, lead, fx = buf(), buf(), buf(), buf()
    nb = int(E.TOTAL_BEATS)
    # headline: piano stabs on each word
    for j, b in enumerate(E.HEAD_BEATS):
        root, ch = PROG[0] if j < 2 else PROG[1]
        for m in ch:
            place(music, keys(m + 12, 1.4, 0.85), b * B, pan=-0.2)
        place(music, keys(root, 1.4, 0.7), b * B)
    place(fx, impact(0.6), E.HEAD_BEATS[-1] * B)
    # strings: whole bars throughout until the break
    for bar in range(0, nb, 4):
        t = bar * B
        if t >= BREAK:
            break
        root, ch = chord_at(t)
        place(music, pad(ch, min(4 * B, BREAK - t) + 0.4, 1300 if t < FACTORY_IN else 2000), t, 0.5 if t < FACTORY_IN else 0.7)
    # groove
    for e8 in range(nb * 2):
        t = e8 * B / 2
        if t >= BREAK:
            break
        root, ch = chord_at(t)
        pos = e8 % 8
        # palm-muted guitar 8ths from the start
        place(music, mguitar(root + 12 if pos % 2 == 0 else root + 19, 0.7 if pos % 2 == 0 else 0.5), t, pan=-0.45)
        if t >= BRANDS_IN:
            place(music, mguitar(root + 24 if pos in (3, 7) else root + 19, 0.35), t, pan=0.45)
        if t < 4 * B:
            continue
        beat = e8 // 2
        if pos % 2 == 0:
            place(drums, kick(0.85 if t < BRANDS_IN else 1.0), t)
            place(music, bass_note(root - 12 if t < FACTORY_IN else root, B * 0.45), t, 0.9)
            if t >= BRANDS_IN and beat % 2 == 1:
                place(drums, snare(0.9), t)
        else:
            if t >= FACTORY_IN:
                place(music, bass_note(root, B * 0.4), t, 0.6)
        place(drums, hat(open_=(pos % 2 == 1 and t >= FACTORY_IN), g=0.7), t, pan=0.3)
        # strummed chord on each bar start in the factory
        if t >= FACTORY_IN and pos == 0 and beat % 4 == 0:
            place(music, strum(ch + (ch[0] + 12,), 4 * B, 0.7), t)

    # transitions in the music
    for tc, kind in SHOT_T:
        root, ch = chord_at(tc)
        if kind == "panels":           # three panels flip = three staggered guitar hits, then crash + toms
            for k in range(3):
                place(music, strum((ch[0] + 12 * (k == 2), ch[1] + 12, ch[2] + 12), 0.8, 0.9, down=k % 2 == 0), tc + (6 + 4 * k) / 30)   # each panel turns edge-on at frame 6 + 4k
            place(drums, crash(0.7), tc)
            for k, m in enumerate((52, 48, 45, 41)):
                place(drums, tom(m, 0.6 + 0.08 * k), tc - B + k * B / 4)
        elif kind == "push":
            place(drums, tom(43, 1.0), tc)
            place(drums, tom(48, 0.7), tc - B / 2)
        elif kind == "split":
            place(drums, snare(0.6), tc - 0.03)
            place(drums, snare(1.0), tc)
        else:
            place(drums, kick(1.1), tc)
    # break, logo
    for k, m in enumerate((55, 52, 50, 48, 45, 43, 41, 40)):
        place(drums, tom(m, 0.5 + 0.06 * k), LOGO_IN - B + k * B / 8)
    place(music, pad((57, 61, 64, 69), HIT - BREAK + 0.3, 1500), BREAK, 0.6)
    place(music, keys(69, 2.0, 0.8), BREAK)
    place(music, keys(73, 2.0, 0.6), BREAK + B)
    place(fx, impact(1.2), HIT)
    place(drums, crash(1.0), HIT)
    tail = E.TOTAL - HIT
    place(music, strum((45, 52, 57, 61, 64, 69), tail + 0.2, 1.4), HIT)
    place(music, pad((45, 57, 61, 64, 69, 76), tail + 0.3, 2400) * np.exp(-tt(tail + 0.3) * 0.15)[:, None], HIT, 1.6)
    for k, m in enumerate((69, 73, 76, 81)):
        place(lead, keys(m, 3.5, 0.8), HIT + B / 2 + k * B / 2, pan=-0.3 + 0.2 * k)
    return drums, reverb(music, 1.8, 0.22), reverb(lead, 2.0, 0.3), reverb(fx, 2.4, 0.2)


def main():
    drums, music, lead, fx = build()
    drums = reverb(drums, 0.9, 0.12)
    drums = np.tanh(drums * 0.8) / 0.8
    mix = drums * 0.55 + music * 1.0 + lead * 0.8 + fx * 0.7
    t = np.arange(N) / SR
    mix = hp(mix, 25)
    mix *= np.clip((E.TOTAL - t) / 0.8, 0, 1)[:, None]
    mix /= np.abs(mix).max()
    mix = np.tanh(mix * 1.4) / np.tanh(1.4) * 0.9
    wavfile.write(sys.argv[1], SR, mix.astype(np.float32))
    print("wrote", sys.argv[1], round(E.TOTAL, 2))


if __name__ == "__main__":
    main()
