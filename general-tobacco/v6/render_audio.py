"""Score for v6 "LAUNCH" (HLP 250): 120 BPM G-major "precision pulse" tech score.
Mechanical 16th ticks, metallic clacks, FM glass-bell motif, 16th sequenced bass, airy maj9 pads, kick / clap.
Transitions are played by the music: shutter slices = 8 rising metallic ticks (one per slice), giant-type reveals =
reversed bell swell into a hit, glass sweeps = FM gliss, cuts = kick + stab, freeze + logo = impacts and a full chord.
No whooshes, no noise risers.  usage: python3 render_audio.py OUT.wav"""
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

import edit as E

SR = 48000
N = int(E.TOTAL * SR)
B = E.BEAT
rng = np.random.default_rng(606)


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



def tick(f=5200, g=1.0):
    t = tt(0.05)
    s = np.sin(2 * np.pi * f * t) * np.exp(-t * 160) + hp(rng.standard_normal(len(t)), 6000) * np.exp(-t * 220) * 0.4
    return s * 0.45 * g


def clack(g=1.0):
    t = tt(0.12)
    s = sum(np.sin(2 * np.pi * f * t) for f in (1420, 2130, 3370)) / 3 * np.exp(-t * 45)
    s += bp(rng.standard_normal(len(t)), 1500, 5000) * np.exp(-t * 70) * 0.5
    return s * 0.5 * g


def fm_bell(m, d=1.6, g=1.0, idx=2.2):
    t = tt(d)
    f = mtof(m)
    mod = np.sin(2 * np.pi * f * 3.5 * t) * idx * np.exp(-t * 3)
    return np.sin(2 * np.pi * f * t + mod) * np.exp(-t * 2.4) * np.clip(t / 0.002, 0, 1) * 0.4 * g


def rev_bell(m, d, g=1.0):
    s = fm_bell(m, d, 1.0, 1.6)[::-1] * np.linspace(0, 1, int(d * SR)) ** 1.5
    return s * g


def gliss(m0, m1, d, g=1.0):
    t = tt(d)
    f = mtof(m0) * (mtof(m1) / mtof(m0)) ** (t / d)
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = np.sin(ph + 1.5 * np.sin(ph * 2.0)) * np.sin(np.pi * t / d) ** 1.5
    return s * 0.3 * g


def seq_bass(m, d):
    t = tt(d)
    v = saw(mtof(m), t)
    e = np.exp(-t * 18)
    v = lp(v, 220) * (1 - e) + lp(v, 1400) * e
    return v * np.exp(-t * 6) * np.clip(t / 0.003, 0, 1) * 0.8


# ---------------------------------------------------------------- arrangement

PROG = [  # Gmaj9, Em9, Cmaj9, D6sus  (root, voicing)
    (43, (59, 62, 66, 69)), (40, (55, 59, 62, 66)), (36, (55, 59, 62, 64)), (38, (57, 59, 62, 67)),
]
MOTIF = [(0, 79), (0.75, 74), (1.5, 76), (2, 78), (3, 74)]          # bell motif (2 beats + echo)
CUTS = [(s["t0"], s["tin"]) for s in E.SHOTS[1:]]
GROOVE_IN = 6 * B
LIFT_IN = 26 * B
FREEZE = E.SHOTS[-1]["t0"]
LOGO_IN, HIT = E.LOGO_IN, E.LOGO_HIT


def chord_at(t):
    return PROG[int((t / B + 1e-6) // 4) % 4]


def build():
    drums, music, lead, fx = buf(), buf(), buf(), buf()
    side = np.ones(N)
    tl = np.arange(N) / SR

    def duck(t0, depth=0.5):
        i = int(t0 * SR)
        j = min(N, i + int(0.3 * SR))
        if i < N:
            side[i:j] = np.minimum(side[i:j], 1 - depth * np.exp(-tl[: j - i] / 0.08))

    nb = int(E.TOTAL_BEATS)
    # pads, whole bars
    for bar in range(0, nb, 4):
        t = bar * B
        if t >= FREEZE:
            break
        root, ch = chord_at(t)
        place(music, pad(ch, min(4 * B, FREEZE - t) + 0.5, 1200 if t < GROOVE_IN else 1900), t, 0.75)
    # intro: ticking + bell motif + sub swell, impact on the title lock
    for k in range(int(GROOVE_IN / (B / 4))):
        t = k * B / 4
        place(drums, tick(5200 if k % 4 else 6400, 0.5 + 0.4 * (k % 4 == 0) + 0.3 * t / GROOVE_IN), t, pan=0.3 if k % 2 else -0.3)
    for b, m in MOTIF:
        place(lead, fm_bell(m, 1.8, 0.9), b * B, pan=0.2)
        place(lead, fm_bell(m + 12, 1.2, 0.25), b * B + 0.375 * B, pan=-0.4)
    place(fx, impact(0.9), E.TITLE_LOCK)
    place(fx, fm_bell(67, 3.0, 1.0, 3.0), E.TITLE_LOCK)
    for k in range(8):   # tom/clack pickup into the groove
        place(drums, clack(0.3 + 0.08 * k), GROOVE_IN - B + k * B / 8, pan=0.2)

    # groove
    for s16 in range(int(GROOVE_IN / (B / 4)), int(FREEZE / (B / 4))):
        t = s16 * B / 4
        pos = s16 % 16
        root, ch = chord_at(t)
        if pos % 4 == 0:
            place(drums, kick(1.0), t)
            duck(t)
        if pos in (4, 12):
            place(drums, clap(0.75), t)
        if pos % 4 == 2:
            place(drums, clack(0.55), t, pan=0.35)
        place(drums, tick(5600, 0.55 if pos % 2 else 0.3), t, pan=-0.3 if pos % 2 else 0.3)
        # 16th sequenced bass: root, octave, fifth pattern
        bm = (0, 12, 7, 12, 0, 12, 10, 12, 0, 12, 7, 12, 0, 14, 12, 7)[pos]
        place(music, seq_bass(root + bm - 12 * (bm > 7), B / 4 * 0.95), t, 0.9)
        # bell arpeggio on 8ths (16ths in the lift)
        if pos % 2 == 0 or t >= LIFT_IN:
            arp = (ch[0] + 12, ch[2] + 12, ch[1] + 12, ch[3] + 12)
            place(lead, fm_bell(arp[(pos // (1 if t >= LIFT_IN else 2)) % 4], 0.6, 0.35 if t < LIFT_IN else 0.3, 1.4), t,
                  pan=0.45 if pos % 4 else -0.45)
    # motif returns every 4 bars
    for bar in (6, 14, 22, 26):
        for b, m in MOTIF:
            if (bar + b) * B < FREEZE:
                place(lead, fm_bell(m, 1.6, 0.8), (bar + b) * B, pan=0.1)

    # transitions in the music
    for tc, kind in CUTS:
        root, ch = chord_at(tc)
        if kind == "type":
            place(lead, rev_bell(ch[3] + 12, B * 1.0, 0.9), tc - B * 1.0)
            place(fx, sub(1.2, root - 12 + 12), tc, 0.7)
            place(fx, fm_bell(ch[3] + 12, 2.0, 0.8), tc)
        elif kind == "slice":
            for k in range(8):
                place(drums, tick(3000 * 2 ** (k / 8), 0.6 + 0.05 * k), tc + k * 0.022, pan=(-1) ** k * 0.6)
            place(drums, clack(0.9), tc)
        elif kind == "glass":
            place(lead, gliss(ch[0], ch[0] + 24, B * 1.2, 0.8), tc - B * 0.4)
            place(lead, fm_bell(ch[0] + 24, 2.0, 0.6), tc + B * 0.8)
        elif kind == "cut":
            place(drums, kick(1.1), tc)
            duck(tc)
            for m in ch:
                place(music, fm_bell(m + 12, 0.9, 0.6, 1.0), tc)
    # freeze: everything stops on a hit, breath, then the logo
    place(fx, impact(1.0), FREEZE)
    place(fx, fm_bell(67, 3.0, 0.9, 2.5), FREEZE)
    place(music, pad((55, 62, 66, 69), HIT - FREEZE + 0.3, 1500), FREEZE, 0.6)
    for k in range(4):
        place(drums, tick(4000 + 800 * k, 0.4 + 0.1 * k), LOGO_IN + k * B / 4)
    place(fx, impact(1.3), HIT)
    tail = E.TOTAL - HIT
    place(music, pad((43, 55, 59, 62, 66, 69), tail + 0.3, 2600) * np.exp(-tt(tail + 0.3) * 0.12)[:, None], HIT - 0.05, 2.8)
    for k, m in enumerate((67, 71, 74, 78, 81)):
        place(lead, fm_bell(m, 4.0, 0.7, 2.0), HIT + k * B / 4, pan=-0.4 + 0.2 * k)
    place(music, seq_bass(31, 2.0) * 1.0, HIT)

    music *= side[:, None]
    return drums, reverb(music, 2.2, 0.25), reverb(lead, 2.4, 0.32), reverb(fx, 2.5, 0.2)


def main():
    drums, music, lead, fx = build()
    drums = np.tanh(drums * 0.8) / 0.8
    mix = drums * 0.5 + music * 1.0 + lead * 0.85 + fx * 0.7
    t = np.arange(N) / SR
    mix = hp(mix, 25)
    mix *= np.clip((E.TOTAL - t) / 0.8, 0, 1)[:, None]
    mix /= np.abs(mix).max()
    mix = np.tanh(mix * 1.4) / np.tanh(1.4) * 0.9
    wavfile.write(sys.argv[1], SR, mix.astype(np.float32))
    print("wrote", sys.argv[1], round(E.TOTAL, 2))


if __name__ == "__main__":
    main()
