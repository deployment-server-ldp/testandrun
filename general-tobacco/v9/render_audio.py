"""Score for v9 "LINE & TAG": 92 BPM cinematic hip-hop in C minor (Cm - Ab - Eb - Bb).
Boom-bap kick/snare with clap, 16th hats with triplet rolls, gliding 808 bass, felt-piano motif, pizzicato
ostinato (Karplus-Strong), string pad, and orchestral hits (brass + strings stab + timpani + sub) as the cinematic
impacts. Transitions ride the score: card-from-the-station = orchestral hit, conveyor slide = rising pizzicato run
into a snare, line wipe = piano chord + crash, beat cut-ins = kick + 808 accent. No whooshes, no risers.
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
rng = np.random.default_rng(909)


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



# ---------------------------------------------------------------- v9 instruments

def b808(m, d, g=1.0, glide_from=None):
    t = tt(d)
    f = np.full(len(t), mtof(m))
    if glide_from is not None:
        f = mtof(m) + (mtof(glide_from) - mtof(m)) * np.exp(-t * 14)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR)
    s = np.tanh(s * 1.8) * np.clip(t / 0.003, 0, 1) * np.exp(-t * 1.3) * np.clip((d - t) / 0.05, 0, 1)
    return s * g


def timpani(m=36, g=1.0):
    t = tt(2.0)
    f = mtof(m) * (1 + 0.08 * np.exp(-t * 8))
    s = sum(np.sin(2 * np.pi * f * r * t) * np.exp(-t * (2.0 + 1.5 * k)) / (k + 1)
            for k, r in enumerate((1.0, 1.5, 1.98)))
    s += lp(rng.standard_normal(len(t)), 500) * np.exp(-t * 30) * 0.4
    return s * g * 0.8


def pizz(m, g=1.0):
    s = ks(mtof(m), 0.4, 0.993, 0.45)
    t = tt(0.4)
    return lp(s, 3000) * np.exp(-t * 7) * g * 0.7


def orch_hit(ch, g=1.0):
    """brass + strings stab + timpani + sub = cinematic orchestral hit"""
    top = tuple(m + 12 for m in ch)
    out = brass(top, 0.6, 1.0)
    st = supersaw(tuple(m + 24 for m in ch), 0.5, 4500, 0.004) * np.exp(-tt(0.5) * 5)[:, None]
    n = max(len(out), len(st))
    o = np.zeros((n, 2))
    o[:len(out)] += out
    o[:len(st)] += st * 1.4
    return o * g


# ---------------------------------------------------------------- arrangement

PROG = [(36, (48, 51, 55, 60)), (32, (48, 51, 56, 60)), (39, (51, 55, 58, 63)), (34, (50, 53, 58, 62))]  # Cm Ab Eb Bb
MOTIF = [0, 2, 3, 2, 1, 2, 3, 1]          # chord-tone indices, 8ths
KICK16 = [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0]
DRUMS_IN = 8 * B
LOGO_IN, HIT = E.LOGO_IN, E.LOGO_HIT
OUT_T0 = E.SHOTS[-1]["t0"]
PIZZ_IN = [s["t0"] for s in E.SHOTS if s["name"] == "transfer"][0]


def chord_at(t):
    return PROG[int((t / B + 1e-6) // 4) % 4]


def build():
    drums, music, orch, fx = buf(), buf(), buf(), buf()
    nb = int(math.ceil(HIT / B))
    for s16 in range(nb * 4):
        t = s16 * B / 4
        if t >= HIT - 1e-6:
            break
        root, ch = chord_at(t)
        pos = s16 % 16
        bar = s16 // 16
        thin = t >= OUT_T0 + 2 * B            # thin out under the logo build
        # piano motif (8ths) all the way
        if pos % 2 == 0:
            m = ch[MOTIF[(pos // 2) % 8]] + 12
            place(music, keys(m, 1.4, 0.55 if pos % 4 else 0.7), t, pan=-0.25)
        if t < DRUMS_IN:
            continue
        if KICK16[pos] or (bar % 2 == 1 and pos == 13):
            if not thin or pos == 0:
                place(drums, kick(1.0), t)
        if pos in (4, 12) and not thin:
            place(drums, snare(0.8), t)
            place(drums, clap(0.55), t)
        if not thin:
            place(drums, hat(False, 0.65 if pos % 2 else 0.9), t, pan=0.3)
            if pos == 14 and bar % 2 == 1:                               # triplet roll into the next bar
                for k in range(1, 4):
                    place(drums, hat(False, 0.5), t + k * B / 6, pan=0.3)
        # 808: root on the kick hits, glides on bar changes
        if KICK16[pos] and not (thin and pos):
            gl = PROG[(bar - 1) % 4][0] + 12 if pos == 0 else None
            place(music, b808(root + 12 - 12 * (root > 35), B * (1.6 if pos == 0 else 0.7), 0.8,
                              glide_from=None if gl is None else gl - 12 * (gl > 47)), t)
        # pizzicato ostinato from the conveyor on
        if t >= PIZZ_IN and not thin:
            m = ch[(pos * 3) % 4] + 12 * (pos % 8 >= 4)
            place(music, pizz(m + 12, 0.55 if pos % 4 else 0.8), t, pan=0.45)
    # string pad, whole bars
    for bar in range(0, nb // 4 + 1):
        t = bar * 4 * B
        if t >= HIT:
            break
        root, ch = chord_at(t)
        place(music, pad(tuple(m + 12 for m in ch), min(4 * B, HIT - t) + 0.5, 1500 if t < PIZZ_IN else 2300), t,
              0.4 if t < PIZZ_IN else 0.55)
    # transitions & labels in the score
    for s in E.SHOTS:
        tc, kind = s["t0"], s["tin"]
        root, ch = chord_at(tc + 0.01)
        if kind == "open":
            place(orch, orch_hit(ch, 1.0), tc + 0.03)
            place(fx, impact(0.8), tc + 0.03)
            place(drums, timpani(36, 0.9), tc + 0.03)
        elif kind == "dot":
            place(orch, orch_hit(ch, 1.0), tc)
            place(drums, timpani(root if root > 33 else root + 12, 1.0), tc)
            place(fx, sub(1.2, 31), tc, 0.7)
        elif kind == "conveyor":
            n = 6
            for k in range(n):                                          # pizz run up while the shot slides in
                place(music, pizz(ch[k % 4] + 12 * (1 + k // 4), 0.9), tc + k * (14 / 30) / n, pan=-0.5 + 0.2 * k)
            place(drums, snare(1.0), tc + 14 / 30)
            place(drums, crash(0.4), tc + 14 / 30)
        elif kind == "line":
            for m in ch:
                place(music, keys(m + 12, 2.0, 0.9), tc, pan=-0.2)
            place(drums, crash(0.7), tc)
            place(drums, kick(1.1), tc)
        elif kind == "punch":
            place(drums, kick(1.0), tc)
            place(music, b808(root + 12 - 12 * (root > 35), 0.5, 0.6), tc)
    # logo: timpani roll -> hit
    for k in range(8):
        place(drums, timpani(36, 0.25 + 0.08 * k), LOGO_IN - B + k * B / 8)
    final = (48, 51, 55, 60)
    place(orch, orch_hit(final, 1.4), HIT)
    place(fx, impact(1.2), HIT)
    place(drums, crash(1.0), HIT)
    place(drums, timpani(36, 1.2), HIT)
    tail = E.TOTAL - HIT
    place(music, pad((36, 48, 55, 60, 63, 67), tail + 0.4, 2200) * np.exp(-tt(tail + 0.4) * 0.25)[:, None], HIT, 1.2)
    for k, m in enumerate((72, 75, 79, 84)):
        place(music, keys(m, 2.4, 0.7), HIT + B / 2 + k * B / 2, pan=-0.3 + 0.2 * k)
    place(music, b808(36, 2.6, 0.9), HIT)
    return drums, reverb(music, 1.8, 0.22), reverb(orch, 2.2, 0.28), reverb(fx, 2.4, 0.2)


def main():
    drums, music, orch, fx = build()
    drums = reverb(drums, 0.8, 0.1)
    drums = np.tanh(drums * 0.8) / 0.8
    t = np.arange(N) / SR
    mix = drums * 0.6 + music * 0.95 + orch * 0.85 + fx * 0.7
    mix = hp(mix, 25)
    mix *= np.clip((E.TOTAL - t) / 0.8, 0, 1)[:, None]
    mix /= np.abs(mix).max()
    mix = np.tanh(mix * 1.4) / np.tanh(1.4) * 0.9
    wavfile.write(sys.argv[1], SR, mix.astype(np.float32))
    print("wrote", sys.argv[1], round(E.TOTAL, 2))


if __name__ == "__main__":
    main()
