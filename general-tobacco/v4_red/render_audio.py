"""Score for v4 RED: 110 BPM A-minor modern cinematic electronic (no ethnic instruments).
Felt-piano + pluck arpeggio intro, four-on-the-floor kick, claps, offbeat hats, pumping sub bass, sidechained
supersaw chords, a bright pluck lead in the tray/quality sections. Cuts land on chord stabs, sections on
kick + sub + crash, logo on a big impact chord. No whooshes and no noise risers.
usage: python3 render_audio.py OUT.wav"""
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

import edit as E

SR = 48000
N = int(E.TOTAL * SR)
B = E.BEAT
rng = np.random.default_rng(71)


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


# ---------------------------------------------------------------- arrangement

GRID0 = 3                        # bars start on beat 3 (title lock), 7, 11, 15 ...
PROG = [  # Am  F  C  G   (root, chord tones)
    (45, (57, 60, 64)), (41, (57, 60, 65)), (48, (55, 60, 64)), (43, (55, 59, 62)),
]
SECT = [b * B for b in E.SECTION_BEATS]
CUTS = [s["t0"] for s in E.SHOTS[1:]]
LOGO_IN, HIT = E.LOGO_IN, E.LOGO_HIT
DRUMS_IN, FULL_IN = 7 * B, 15 * B


def chord_at(b):
    return PROG[int((b - GRID0) // 4) % 4] if b >= GRID0 else PROG[0]


def build():
    drums, music, lead, fx = buf(), buf(), buf(), buf()
    side = np.ones(N)
    tl = np.arange(N) / SR

    def duck(t0, depth=0.65):
        i = int(t0 * SR)
        j = min(N, i + int(0.35 * SR))
        if i < N:
            side[i:j] = np.minimum(side[i:j], 1 - depth * np.exp(-tl[: j - i] / 0.09))

    # intro: felt piano + filtered arpeggio, impact on the title lock
    for b, m in ((0, 69), (0.5, 72), (1, 76), (1.5, 79), (2, 76), (2.5, 72)):
        place(music, keys(m, 2.5, 0.6), b * B, pan=-0.2 + 0.1 * (m % 3))
    place(music, pad((45, 57, 60, 64), 8 * B + 1), 0.0, 0.5)
    place(fx, impact(0.9), E.TITLE_LOCK)
    place(fx, crash(0.6), E.TITLE_LOCK)

    nb = int(E.TOTAL_BEATS)
    for b16 in range(nb * 4):
        b = b16 / 4
        t = b * B
        if b < GRID0 or (LOGO_IN <= t < HIT):
            continue
        root, ch = chord_at(b)
        arp = (ch[0], ch[1], ch[2], ch[1] + 12, ch[2], ch[1], ch[0] + 12, ch[2])
        if t < HIT:
            bright = 1200 if t < DRUMS_IN else (2200 if t < FULL_IN else 4200)
            place(music, pluck(arp[b16 % 8] + 12, 0.3, bright, 0.55), t, pan=0.35 if b16 % 2 else -0.35)
        if t >= HIT:
            continue
        if b16 % 4 == 0:  # quarter notes
            beat = int(b)
            if t >= DRUMS_IN:
                place(drums, kick(1.0 if t >= FULL_IN else 0.7), t)
                duck(t)
                if t >= FULL_IN and (beat - GRID0) % 2 == 1:
                    place(drums, clap(0.9), t, pan=0.05)
            if (beat - GRID0) % 4 == 0:
                place(music, pad(ch, 4 * B + 0.6, 1100 if t < FULL_IN else 1800), t, 0.55)
                if t >= FULL_IN:
                    place(music, supersaw(ch, 4 * B, 3000, 0.02), t, 0.55)
        if b16 % 4 == 2 and t >= DRUMS_IN:  # offbeat 8ths: hat + bass
            place(drums, hat(open_=t >= FULL_IN, g=0.8), t, pan=0.3)
            place(music, bass_note(root - 12 + 12 * (t >= FULL_IN), B / 2 * 0.9), t, 0.9)
        if b16 % 2 == 1 and t >= FULL_IN:
            place(drums, hat(g=0.45), t, pan=-0.3)

    # pluck lead melody over tray filling + quality check
    mel = [(0, 76), (1, 74), (1.5, 72), (2, 74), (3, 76), (4, 77), (5, 76), (5.5, 74), (6, 72), (7, 71),
           (8, 72), (9, 74), (10, 76), (11, 79), (12, 81), (14, 79), (15, 76)]
    for start in (39, 55):
        for b, m in mel:
            if (start + b) * B < LOGO_IN:
                place(lead, pluck(m, 0.6, 5000, 0.8), (start + b) * B, pan=0.1)
                place(lead, pluck(m + 12, 0.4, 6000, 0.25), (start + b) * B + B * 0.75, pan=-0.4)  # echo

    # cuts: chord stab; sections: kick + sub + crash + stab
    for tc in CUTS:
        _, ch = chord_at(tc / B + 1e-6)
        place(music, supersaw(ch + (ch[0] + 12,), 0.5, 5000, 0.003) * np.exp(-tt(0.5) * 5)[:, None], tc, 0.9)
    for tc in SECT:
        place(fx, sub(1.6, 33), tc, 0.9)
        place(fx, crash(0.8), tc)

    # build into the logo: 16th snare-clap roll rising in level, pitched pluck climb; then a breath
    for k in range(16):
        tb = LOGO_IN - 2 * B + k * B / 8
        place(drums, clap(0.25 + 0.05 * k), tb)
        place(music, pluck(69 + k, 0.2, 5000, 0.3 + 0.03 * k), tb)
    place(music, pad((45, 57, 64, 69), HIT - LOGO_IN + 0.2, 1500), LOGO_IN, 0.6)
    place(fx, impact(1.2), HIT)
    place(fx, crash(1.0), HIT)
    place(music, supersaw((45, 57, 64, 69, 72, 76), E.TOTAL - HIT, 3500, 0.005) * np.exp(-tt(E.TOTAL - HIT) * 0.22)[:, None], HIT, 1.8)
    place(music, pad((33, 45, 57, 64, 69), E.TOTAL - HIT + 0.5, 1600), HIT - 0.3, 1.6)
    for k, m in enumerate((69, 72, 76, 81)):
        place(music, keys(m, 5.0, 0.7), HIT + k * B / 2, pan=-0.3 + 0.2 * k)

    music *= side[:, None]
    return drums, reverb(music, 2.2, 0.28), reverb(lead, 2.0, 0.3), reverb(fx, 2.5, 0.2)


def main():
    drums, music, lead, fx = build()
    drums = np.tanh(drums * 0.8) / 0.8
    mix = drums * 0.55 + music * 1.0 + lead * 0.7 + fx * 0.7
    t = np.arange(N) / SR
    mix = hp(mix, 25)
    mix *= np.clip((E.TOTAL - t) / 0.8, 0, 1)[:, None]
    mix /= np.abs(mix).max()
    mix = np.tanh(mix * 1.4) / np.tanh(1.4) * 0.9
    wavfile.write(sys.argv[1], SR, mix.astype(np.float32))
    print("wrote", sys.argv[1], round(E.TOTAL, 2))


if __name__ == "__main__":
    main()
