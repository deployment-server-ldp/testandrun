"""Score for v11 "FOLD & RULE": 105 BPM synthwave in F# minor (F#m - D - A - E), gated snare, saw arps, analog pads.
Driving 8th saw bass, 16th saw/pulse arpeggio, gated-reverb snare, analog pads and a vibrato saw lead.
Page-folds land on a tom fill into gated snare + crash + sub, diagonal splits on a bright arp stab + crash,
cut-ins on kick + snare. No whooshes, no risers. Logo on impact + big F#m chord.  usage: python3 render_audio.py OUT.wav"""
import math
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

import edit as E

SR = 48000
N = int(E.TOTAL * SR)
B = E.BEAT
rng = np.random.default_rng(1111)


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



# ---------------------------------------------------------------- v11 instruments

def gsnare(g=1.0):
    """80s gated-reverb snare: body + noise, a dense short reverb cut hard at ~0.28 s."""
    t = tt(0.45)
    body = np.sin(2 * np.pi * 190 * t * (1 + 0.4 * np.exp(-t * 40))) * np.exp(-t * 22)
    nz = bp(rng.standard_normal(len(t)), 900, 7000) * np.exp(-t * 9)
    tail = bp(rng.standard_normal(len(t)), 600, 6000) * 0.55
    gate = np.clip((0.28 - t) / 0.03, 0, 1)
    s = body * 0.7 + nz * 0.6 + tail * gate
    return np.tanh(s * 1.3) * g * 0.8


def sawbass(m, d, g=1.0):
    t = tt(d)
    f = mtof(m)
    s = saw(f, t) + 0.5 * saw(f * 1.005, t, 0.3)
    s = lp(s, 1200, 2) * np.clip(t / 0.004, 0, 1) * np.clip((d - t) / 0.02, 0, 1)
    return np.tanh(s * 1.5) * g * 0.5


def arp(m, d=0.16, g=1.0, cut=2600):
    t = tt(d + 0.05)
    f = mtof(m)
    s = saw(f, t) * 0.6 + np.sign(np.sin(2 * np.pi * f * t)) * 0.3
    s = lp(s, cut, 2) * env(t, 0.003, 9.0)
    return s * g * 0.35


def lead_note(m, d, g=1.0):
    t = tt(d + 0.3)
    vib = 1 + 0.004 * np.sin(2 * np.pi * 5.5 * t) * np.clip((t - 0.25) / 0.3, 0, 1)
    f = mtof(m)
    ph = np.cumsum(f * vib) / SR
    s = (2 * (ph % 1) - 1) * 0.5 + (2 * ((ph * 1.003) % 1) - 1) * 0.5
    s = lp(s, 3200, 2) * np.clip(t / 0.02, 0, 1) * np.clip((d + 0.3 - t) / 0.3, 0, 1)
    return s * g * 0.3


def build():
    drums, music, lead, fx = buf(), buf(), buf(), buf()
    nb = int(math.ceil(HIT / B))
    for s16 in range(nb * 4):
        t = s16 * B / 4
        if t >= HIT - 1e-6:
            break
        root, ch = chord_at(t)
        pos = s16 % 16
        bar = s16 // 16
        full = INTRO <= t < LAST + 2 * B
        if t >= INTRO * 0.5 and t < LAST + 2 * B:
            if pos in (0, 8) or (pos == 10 and bar % 2):
                place(drums, kick(1.0 if full else 0.7), t)
            if pos in (4, 12) and full:
                place(drums, gsnare(0.85), t)
            if pos % 2 == 0:
                place(drums, hat(False, 0.35 if pos % 4 else 0.5), t, pan=-0.25)
            if pos in (6, 14) and full:
                place(drums, hat(True, 0.2), t, pan=0.25)
        # driving 8th saw bass
        if pos % 2 == 0 and t >= INTRO * 0.5:
            m = root + (12 if pos in (6, 14) else 0)
            place(music, sawbass(m, B / 2 * 0.85, 0.9 if full else 0.6), t)
        # 16th arpeggio
        if full or t < INTRO:
            m = ch[ARP[pos % 8]] + 12
            place(music, arp(m, 0.16, 0.55 if full else 0.35, 2200 + 900 * (pos % 4 == 0)), t,
                  pan=0.35 * math.sin(pos * 0.8))
    # analog pad every bar, lead melody once the drums are in
    mel = [(0, 73, 2), (2, 76, 1), (3, 78, 1), (4, 76, 3), (7, 73, 1),
           (8, 74, 2), (10, 73, 1), (11, 69, 1), (12, 71, 4)]
    for bar in range(0, nb // 4 + 1):
        t = bar * 4 * B
        if t >= HIT:
            break
        root, ch = chord_at(t)
        place(music, pad(tuple(m + 12 for m in ch), min(4 * B, HIT - t) + 0.6, 1500), t, 0.5)
    t = INTRO
    while t < LOGO_IN - 1e-6:
        for st, m, d in mel:
            tn = t + st * B / 2
            if tn + 0.05 < LOGO_IN:
                place(lead, lead_note(m, min(d * B / 2, LOGO_IN - tn), 0.8), tn, pan=0.1)
        t += 8 * B
    # transitions: the music marks them, no whooshes
    for s in E.SHOTS:
        tc, kind = s["t0"], s["tin"]
        root, ch = chord_at(tc + 0.01)
        if kind in ("fold", "open"):
            mid = tc + E.TDUR[kind] / 2 / 30
            for k, m in enumerate((52, 48, 45, 41)):
                place(drums, tom(m, 0.45 + 0.12 * k), mid - B + k * B / 4, pan=0.4 - 0.27 * k)
            place(drums, gsnare(1.0), mid)
            place(drums, kick(1.1), mid)
            place(drums, crash(0.55), mid)
            place(fx, sub(1.2, root - 12 if root > 40 else root), mid, 0.7)
        elif kind == "split":
            mid = tc + E.TDUR[kind] / 2 / 30
            place(drums, crash(0.4), mid)
            place(drums, kick(0.9), mid)
            for k, m in enumerate(ch):
                place(lead, arp(m + 24, 0.5, 0.7, 3800), mid + k * 0.02, pan=-0.3 + 0.2 * k)
        elif kind == "punch":
            place(drums, kick(0.9), tc)
            place(drums, gsnare(0.55), tc)
    # outro / logo
    for k in range(4):
        place(drums, gsnare(0.35 + 0.15 * k), HIT - B + k * B / 4)
    place(fx, impact(1.2), HIT)
    place(drums, crash(1.0), HIT)
    place(drums, kick(1.2), HIT)
    tail = E.TOTAL - HIT
    final = (42, 54, 61, 66, 69, 73)
    env_t = np.exp(-tt(tail + 0.4) * 0.35)[:, None]
    place(music, pad(tuple(m + 12 for m in final[1:]), tail + 0.4, 2200) * env_t, HIT, 1.3)
    place(lead, lead_note(78, tail * 0.8, 0.7), HIT + 0.05, pan=0.1)
    for k, m in enumerate((66, 69, 73, 78)):
        place(lead, arp(m + 12, 0.4, 0.5, 3000), HIT + B + k * B / 2, pan=-0.3 + 0.2 * k)
    place(music, sub(3.0, 30), HIT)
    return drums, reverb(music, 1.8, 0.22), reverb(lead, 2.4, 0.32), reverb(fx, 2.4, 0.2)


# ---------------------------------------------------------------- arrangement

# F#m - D - A - E  (root, chord tones)
PROG = [(30, (54, 57, 61, 64)), (26, (50, 54, 57, 61)), (33, (52, 57, 61, 64)), (28, (52, 56, 59, 64))]
ARP = [0, 1, 2, 3, 2, 1, 3, 2]
LOGO_IN, HIT = E.LOGO_IN, E.LOGO_HIT
INTRO = E.SHOTS[1]["t0"]
LAST = E.SHOTS[-1]["t0"]


def chord_at(t):
    return PROG[int((t / B + 1e-6) // 4) % 4]


def main():
    drums, music, lead, fx = build()
    drums = reverb(drums, 0.5, 0.06)
    drums = np.tanh(drums * 0.9) / 0.9
    t = np.arange(N) / SR
    mix = drums * 0.55 + music * 0.85 + lead * 0.8 + fx * 0.7
    mix = hp(mix, 25)
    mix *= np.clip((E.TOTAL - t) / 0.8, 0, 1)[:, None]
    mix /= np.abs(mix).max()
    mix = np.tanh(mix * 1.4) / np.tanh(1.4) * 0.9
    wavfile.write(sys.argv[1], SR, mix.astype(np.float32))
    print("wrote", sys.argv[1], round(E.TOTAL, 2))


if __name__ == "__main__":
    main()
