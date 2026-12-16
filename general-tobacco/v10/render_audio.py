"""Score for v10 "SPLIT-FLAP": 174 BPM liquid drum & bass in D minor (Dm9 - Bbmaj7 - Gm9 - A7sus).
Two-step breakbeat (kick 1 & 2-and, snare 2 & 4, ghost snares, rides/shakers), deep sub bass, warm Rhodes chords,
airy string pad, plucked arpeggio, felt-piano top line. The 3D cube turns land on a snare fill into crash + sub drop,
whips on a tom pickup into the downbeat, cut-ins on kick + snare. The split-flap labels tick in with the hats.
No whooshes, no risers. Logo on impact + big chord.  usage: python3 render_audio.py OUT.wav"""
import math
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

import edit as E

SR = 48000
N = int(E.TOTAL * SR)
B = E.BEAT
rng = np.random.default_rng(1010)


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



# ---------------------------------------------------------------- arrangement

PROG = [(38, (53, 57, 60, 64)), (34, (50, 53, 57, 58)), (31, (50, 53, 55, 58)), (33, (52, 55, 57, 62))]
ARP = [0, 1, 2, 3, 2, 1, 3, 2]
LOGO_IN, HIT = E.LOGO_IN, E.LOGO_HIT
INTRO = E.SHOTS[2]["t0"]                       # drums fully in from the first cube
LAST = E.SHOTS[-1]["t0"]


def chord_at(t):
    return PROG[int((t / B + 1e-6) // 4) % 4]


def ride(g=1.0):
    t = tt(0.4)
    s = hp(rng.standard_normal(len(t)), 6000) * np.exp(-t * 9) * 0.3
    s += hp(np.sin(2 * np.pi * 5100 * t) * np.sin(2 * np.pi * 7300 * t), 4000) * np.exp(-t * 6) * 0.15
    return s * g


def build():
    drums, music, lead, fx = buf(), buf(), buf(), buf()
    nb = int(math.ceil(HIT / B))
    for s8 in range(nb * 2):
        t = s8 * B / 2
        if t >= HIT - 1e-6:
            break
        root, ch = chord_at(t)
        pos = s8 % 8                         # 8th notes within the bar (4 beats)
        bar = s8 // 8
        full = INTRO <= t < LAST
        # two-step: kick on 1 and the "and" of 2, snare on 2 and 4
        if t >= INTRO * 0.5 and t < LAST + 2 * B:
            if pos in (0, 3) or (bar % 4 == 3 and pos == 6):
                place(drums, kick(1.0 if full else 0.7), t)
            if pos in (2, 6) and full:
                place(drums, snare(0.9), t)
                place(drums, clap(0.3), t)
            if pos in (5,) and full and bar % 2:
                place(drums, snare(0.25), t + B / 4)                     # ghost
        if t >= INTRO * 0.5 and t < LAST + 2 * B:
            place(drums, ride(0.6 if pos % 2 else 0.85), t, pan=0.35)
            place(drums, hat(False, 0.45), t + B / 4, pan=-0.3)
        # sub bass: long roots, octave pickups
        if pos == 0:
            place(music, sub(4 * B, root - 12 * (root > 35) + 12) * 0.9, t)
        if pos == 7 and full:
            place(music, bass_note(root + 12, B * 0.45) * 0.6, t)
        # Rhodes chords: bar 1 and the "and" of 3
        if pos in (0, 5):
            for m in ch:
                place(music, rhodes(m + 12, B * 2.5, 0.55 if pos else 0.7), t, pan=-0.3)
        # plucked arpeggio (16ths) in the flow
        if full:
            for k in range(2):
                m = ch[ARP[(pos * 2 + k) % 8]] + 24
                place(music, pluck(m, 0.25, 2800, 0.22), t + k * B / 4, pan=0.4 - 0.8 * k)
    # pad + piano top line per bar
    top = [76, 74, 72, 69, 74, 72, 69, 67]
    for bar in range(0, nb // 4 + 1):
        t = bar * 4 * B
        if t >= HIT:
            break
        root, ch = chord_at(t)
        place(music, pad(tuple(m + 12 for m in ch), min(4 * B, HIT - t) + 0.6, 1800), t, 0.45)
        if t >= INTRO and (bar % 2 == 0):
            place(lead, keys(top[(bar // 2) % 8], 1.6, 0.6), t + 1.5 * B, pan=0.15)
            place(lead, keys(top[(bar // 2 + 3) % 8], 1.6, 0.5), t + 2.5 * B, pan=0.15)
    # transitions
    for s in E.SHOTS:
        tc, kind = s["t0"], s["tin"]
        root, ch = chord_at(tc + 0.01)
        if kind in ("cube", "open"):
            mid = tc + E.TDUR[kind] / 2 / 30                             # the cube edge passes the centre
            for k in range(4):
                place(drums, snare(0.35 + 0.15 * k), mid - B + k * B / 4, pan=0.15 * (k - 1.5))
            place(drums, crash(0.75), mid)
            place(drums, kick(1.1), mid)
            place(fx, sub(1.4, 29), mid, 0.8)
            for m in ch:
                place(lead, keys(m + 12, 1.8, 0.6), mid, pan=-0.2)
        elif kind == "whip":
            mid = tc + 5 / 30
            for k, m in enumerate((50, 47, 43)):
                place(drums, tom(m, 0.6 + 0.15 * k), mid - 3 * B / 4 + k * B / 4)
            place(drums, kick(1.0), mid)
            place(drums, crash(0.35), mid)
        elif kind == "punch":
            place(drums, kick(0.9), tc)
            place(drums, snare(0.6), tc)
    # outro / logo
    for k in range(8):
        place(drums, snare(0.2 + 0.1 * k), LOGO_IN + 3 * B + k * B / 8, pan=0.1)
    place(fx, impact(1.2), HIT)
    place(drums, crash(1.0), HIT)
    place(drums, kick(1.2), HIT)
    tail = E.TOTAL - HIT
    final = (38, 50, 57, 60, 64, 69)
    place(music, pad(tuple(m + 12 for m in final[1:]), tail + 0.4, 2400) * np.exp(-tt(tail + 0.4) * 0.3)[:, None], HIT, 1.3)
    for m in final[1:]:
        place(lead, rhodes(m + 12, tail + 0.3, 0.8), HIT, pan=-0.2)
    for k, m in enumerate((74, 77, 81, 86)):
        place(lead, keys(m, 2.4, 0.6), HIT + B + k * B / 2, pan=-0.3 + 0.2 * k)
    place(music, sub(3.0, 26), HIT)
    return drums, reverb(music, 1.8, 0.22), reverb(lead, 2.2, 0.3), reverb(fx, 2.4, 0.2)


def main():
    drums, music, lead, fx = build()
    drums = reverb(drums, 0.6, 0.08)
    drums = np.tanh(drums * 0.9) / 0.9
    t = np.arange(N) / SR
    mix = drums * 0.55 + music * 0.95 + lead * 0.8 + fx * 0.7
    mix = hp(mix, 25)
    mix *= np.clip((E.TOTAL - t) / 0.8, 0, 1)[:, None]
    mix /= np.abs(mix).max()
    mix = np.tanh(mix * 1.4) / np.tanh(1.4) * 0.9
    wavfile.write(sys.argv[1], SR, mix.astype(np.float32))
    print("wrote", sys.argv[1], round(E.TOTAL, 2))


if __name__ == "__main__":
    main()
