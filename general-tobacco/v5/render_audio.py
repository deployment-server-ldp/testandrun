"""Score for v5 "WHITE CARD": 100 BPM D-major orchestral pop.
Felt piano 8th-note pulse, pizzicato string ostinato, marimba hook, warm string section, soft kick / clap / shaker,
timpani + low toms on section hits. The music marks each transition: marimba run into photo-card transitions,
three staggered pizz notes on the three-strip splits, timpani on the zoom, chord stab on hard cuts.
No whooshes, no noise risers.  usage: python3 render_audio.py OUT.wav"""
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

import edit as E

SR = 48000
N = int(E.TOTAL * SR)
B = E.BEAT
rng = np.random.default_rng(505)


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



def pizz(m, g=1.0):
    t = tt(0.5)
    f = mtof(m)
    s = sum(np.sin(2 * np.pi * f * k * t) * np.exp(-t * (9 + 6 * k)) / k ** 1.2 for k in range(1, 6))
    return s * np.clip(t / 0.003, 0, 1) * 0.5 * g


def marimba(m, g=1.0):
    t = tt(1.0)
    f = mtof(m)
    s = np.sin(2 * np.pi * f * t) * np.exp(-t * 5) + 0.35 * np.sin(2 * np.pi * f * 3.93 * t) * np.exp(-t * 18)
    s += 0.12 * np.sin(2 * np.pi * f * 9.2 * t) * np.exp(-t * 40)
    return s * np.clip(t / 0.002, 0, 1) * 0.5 * g


def strings(ms, d, cut=1600, att=0.5):
    s = supersaw(ms, d, cut, att)
    t = tt(d)
    return s * np.clip((d - t) / 0.6, 0, 1)[:, None] * (1 + 0.06 * np.sin(2 * np.pi * 5 * t))[:, None]


def shaker(g=1.0):
    t = tt(0.09)
    return hp(rng.standard_normal(len(t)), 6000) * np.exp(-t * 45) * np.clip(t / 0.01, 0, 1) * 0.35 * g


def timpani(m=38, g=1.0):
    t = tt(2.0)
    f = mtof(m) * (1 + 0.04 * np.exp(-t * 8))
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 2.2) + 0.4 * np.sin(2 * np.pi * np.cumsum(f * 1.5) / SR) * np.exp(-t * 3.5)
    s += lp(rng.standard_normal(len(t)), 500) * np.exp(-t * 30) * 0.5
    return s * 0.8 * g


def tom(m=45, g=1.0):
    t = tt(0.6)
    f = mtof(m) * (1 + 0.5 * np.exp(-t * 20))
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 7) + lp(rng.standard_normal(len(t)), 900) * np.exp(-t * 40) * 0.3) * g


def bell(m, d=3.0, g=1.0):
    t = tt(d)
    f = mtof(m)
    s = sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-t * dk) for r, a, dk in ((1, 1, 1.2), (2.76, 0.4, 2.5), (5.4, 0.2, 5), (8.9, 0.1, 9)))
    return s * 0.25 * g


# ---------------------------------------------------------------- arrangement

PROG = [  # D  A  Bm  G   (bass root, chord)
    (38, (62, 66, 69)), (45, (61, 64, 69)), (47, (62, 66, 71)), (43, (62, 67, 71)),
]
CUTS = [(s["t0"], s["tin"]) for s in E.SHOTS[1:]]
LOGO_IN, HIT = E.LOGO_IN, E.LOGO_HIT
PULSE_IN, KICK_IN, FULL_IN, LIFT_IN = 6 * B, 11 * B, 17 * B, 45 * B
HOOK = [(0, 78), (0.5, 76), (1, 74), (1.5, 76), (2, 78), (3, 81), (4, 79), (4.5, 78), (5, 76), (6, 74), (7, 73)]


def chord_at(t):
    return PROG[int((t / B + 1e-6) // 4) % 4]


def build():
    drums, music, lead, fx = buf(), buf(), buf(), buf()
    side = np.ones(N)
    tl = np.arange(N) / SR

    def duck(t0, depth=0.35):
        i = int(t0 * SR)
        j = min(N, i + int(0.3 * SR))
        if i < N:
            side[i:j] = np.minimum(side[i:j], 1 - depth * np.exp(-tl[: j - i] / 0.1))

    nb = int(E.TOTAL_BEATS)
    # strings: whole-bar chords; lift an octave in the last section
    for bar in range(0, nb, 4):
        t = bar * B
        if t >= LOGO_IN:
            break
        root, ch = chord_at(t)
        d = min(4 * B, LOGO_IN - t) + 0.4
        place(music, strings((root + 12,) + ch, d, 1300 if t < FULL_IN else 2000, 0.6), t, (0.85 if t < PULSE_IN else 0.55) if t < FULL_IN else 0.7)
        if t >= LIFT_IN:
            place(music, strings(tuple(m + 12 for m in ch), d, 2600, 0.3), t, 0.4)
    # intro piano chords + marimba sparkle
    for b, (root, ch) in ((0, PROG[0]), (2, PROG[0]), (4, PROG[1])):
        for j, m in enumerate(ch):
            place(music, keys(m, 3.0, 1.0), b * B + j * 0.02, pan=-0.2 + 0.2 * j)
        place(music, keys(root, 3.0, 0.6), b * B)
    for k, m in enumerate((74, 78, 81, 86, 81, 78)):
        place(lead, marimba(m, 0.5), (0.5 + k * 0.5) * B, pan=0.3)
    place(fx, timpani(38, 1.0), E.TITLE_LOCK)
    place(fx, bell(86, 3.0, 0.8), E.TITLE_LOCK)

    for b8 in range(nb * 2):
        t = b8 * B / 2
        if t < PULSE_IN or LOGO_IN <= t:
            continue
        root, ch = chord_at(t)
        pos = b8 % 8
        # piano 8th pulse
        place(music, keys(ch[pos % 3] + (12 if pos in (3, 7) else 0), 0.9, 0.45 if pos % 2 else 0.6), t, pan=-0.25)
        # pizz ostinato (16ths in pairs)
        pz = (ch[0] - 12, ch[1] - 12, ch[2] - 12, ch[1] - 12)
        place(music, pizz(pz[pos % 4], 0.8), t, pan=0.35)
        if t >= FULL_IN:
            place(music, pizz(pz[(pos + 2) % 4] + 12, 0.45), t + B / 4, pan=0.5)
        # bass
        if t >= KICK_IN and pos % 2 == 0:
            place(music, bass_note(root - 12 if t >= FULL_IN else root - 12, B * 0.45), t, 0.8)
        # drums
        if t >= KICK_IN and pos % 2 == 0:
            beat = b8 // 2
            if t >= FULL_IN or beat % 2 == 0:
                place(drums, kick(0.9 if t >= FULL_IN else 0.7), t)
                duck(t)
            if t >= FULL_IN and beat % 2 == 1:
                place(drums, clap(0.7), t)
        if t >= PULSE_IN:
            place(drums, shaker(0.9 if pos % 2 else 0.5), t, pan=0.4)
            if t >= FULL_IN:
                place(drums, shaker(0.4), t + B / 4, pan=0.45)

    # marimba hook (2 bars) in the middle and last sections
    for start in (29, 37, 45, 49):
        for b, m in HOOK:
            if (start + b) * B < LOGO_IN:
                place(lead, marimba(m, 0.9), (start + b) * B, pan=0.15)
                if start >= 45:
                    place(lead, marimba(m - 12, 0.5), (start + b) * B, pan=-0.2)

    # music marks every transition
    for tc, kind in CUTS:
        root, ch = chord_at(tc)
        if kind == "card":
            for k, m in enumerate((ch[0], ch[1], ch[2], ch[0] + 12, ch[1] + 12, ch[2] + 12)):
                place(lead, marimba(m, 0.45 + 0.08 * k), tc - B + k * B / 6, pan=-0.4 + 0.16 * k)
            place(fx, timpani(root - 12 + 12, 0.6), tc)
        elif kind == "split":
            for k in range(3):
                place(lead, pizz(ch[k] + 12, 1.4), tc + k * 0.06, pan=-0.6 + 0.6 * k)
            place(fx, tom(45, 0.8), tc)
        elif kind == "zoom":
            place(fx, timpani(38, 1.0), tc + 5 / 30)
            place(fx, tom(50, 0.7), tc - B / 2)
            place(fx, tom(45, 0.8), tc - B / 4)
        else:
            for m in ch:
                place(music, keys(m + 12, 1.2, 0.8), tc)
            place(drums, kick(1.0), tc)
            duck(tc)
    for tc in (FULL_IN, LIFT_IN):
        place(fx, timpani(38, 1.1), tc)
        place(fx, sub(1.4, 38), tc, 0.6)

    # build into the logo: tom run, breath, big final chord
    for k, m in enumerate((43, 45, 47, 50, 52, 55, 57, 59)):
        place(fx, tom(m, 0.45 + 0.07 * k), LOGO_IN - B + k * B / 8)
    place(music, strings((50, 62, 66, 69), HIT - LOGO_IN + 0.3, 1500, 0.2), LOGO_IN, 0.6)
    place(fx, timpani(38, 1.4), HIT)
    place(fx, impact(0.7), HIT)
    tail = E.TOTAL - HIT
    place(music, strings((38, 50, 62, 66, 69, 74), tail + 0.3, 2400, 0.02) * np.exp(-tt(tail + 0.3) * 0.25)[:, None], HIT, 1.4)
    for k, m in enumerate((62, 66, 69, 74)):
        place(music, keys(m, 4.0, 0.8), HIT + k * 0.02, pan=-0.3 + 0.2 * k)
    place(lead, bell(86, 4.0, 1.0), HIT)
    place(lead, bell(90, 4.0, 0.6), HIT + B)

    music *= side[:, None]
    return drums, reverb(music, 2.2, 0.26), reverb(lead, 2.0, 0.3), reverb(fx, 2.4, 0.22)


def main():
    drums, music, lead, fx = build()
    drums = np.tanh(drums * 0.8) / 0.8
    mix = drums * 0.45 + music * 1.0 + lead * 0.8 + fx * 0.75
    t = np.arange(N) / SR
    mix = hp(mix, 25)
    mix *= np.clip((E.TOTAL - t) / 0.8, 0, 1)[:, None]
    mix /= np.abs(mix).max()
    mix = np.tanh(mix * 1.4) / np.tanh(1.4) * 0.9
    wavfile.write(sys.argv[1], SR, mix.astype(np.float32))
    print("wrote", sys.argv[1], round(E.TOTAL, 2))


if __name__ == "__main__":
    main()
