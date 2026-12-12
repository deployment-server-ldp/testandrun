"""Score for v8 "REEL TO REEL": 118 BPM nu-disco / funk in Bb (Ebmaj7 - Dm7 - Gm7 - F7).
Four-on-the-floor kick, claps, open off-beat hats, shaker 16ths, disco octave bass, Nile-style muted guitar
16ths (Karplus-Strong), FM Rhodes stabs, string section, synth-brass stabs. The transitions ride the band: every
iris opens on a brass chord + soft crash, every clock wipe on a brass fall with a Rhodes run, every zoom-through on
a brass stab with a sub drop, cuts on a guitar chop + kick. 2-bar break with a snare roll (no risers, no whooshes)
into the drop; logo on a brass hit + impact.  usage: python3 render_audio.py OUT.wav"""
import math
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

import edit as E

SR = 48000
N = int(E.TOTAL * SR)
B = E.BEAT
rng = np.random.default_rng(808)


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

PROG = [  # Ebmaj7, Dm7, Gm7, F7  (bass root, chord voicing)
    (39, (51, 55, 58, 62)), (38, (50, 53, 57, 60)), (43, (55, 58, 62, 65)), (41, (53, 57, 60, 63)),
]
GUIT = [(63, 67, 70, 74), (62, 65, 69, 72), (62, 67, 70, 74), (63, 65, 69, 72)]
FUNK16 = [1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0]
EP_HITS = [1.5, 3.0, 3.75]           # beats within the bar
BREAK0, DROP = 56 * B, 64 * B
LOGO_IN, HIT = E.LOGO_IN, E.LOGO_HIT
HERO = E.SHOTS[-1]["t0"]


def chord_at(t):
    return PROG[int((t / B + 1e-6) // 4) % 4]


def bar_idx(t):
    return int((t / B + 1e-6) // 4) % 4


def build():
    drums, music, brs, fx = buf(), buf(), buf(), buf()
    nb = int(math.ceil(HIT / B))
    for s16 in range(nb * 4):
        t = s16 * B / 4
        if t >= HIT - 1e-6:
            break
        bi = bar_idx(t)
        root, ch = PROG[bi]
        pos = s16 % 16
        beat = s16 // 4
        brk = BREAK0 <= t < DROP
        intro = t < 8 * B
        outro = t >= HERO
        drop = DROP <= t < HERO
        # --- drums
        if pos % 4 == 0 and not intro and not brk:
            place(drums, kick(1.0), t)
        if pos % 4 == 0 and intro and beat >= 4:
            place(drums, kick(0.75), t)
        if pos in (4, 12) and not intro and not brk:
            place(drums, clap(0.8), t)
            place(drums, snare(0.35), t)
        if pos % 4 == 2 and not intro and not brk:
            place(drums, hat(True, 0.75 if drop else 0.6), t, pan=0.25)
        place(drums, shaker((0.9 if pos % 2 else 0.55) * (0.6 if brk else 1.0)), t, pan=-0.3)
        if brk and t >= DROP - 4 * B:                                    # snare roll build (bar 16)
            u = (t - (DROP - 4 * B)) / (4 * B)
            place(drums, snare(0.25 + 0.75 * u), t, pan=0.1 * math.sin(s16))
            if u > 0.5:
                place(drums, snare(0.3 + 0.6 * u), t + B / 8, pan=-0.1)
        # --- bass: disco octaves on 8ths
        if pos % 2 == 0 and not (brk and t < DROP - 4 * B and pos % 8):
            oct_ = 12 if (pos // 2) % 2 else 0
            g = 0.55 if intro else 0.9
            place(music, dbass(root - 12 + oct_ + 12 * (root < 40), B * 0.42, g), t)
        # --- guitar chops
        if FUNK16[pos] and not intro and not brk:
            acc = 1.0 if pos in (2, 10, 13) else 0.6
            place(music, chop(GUIT[bi], 0.9 * acc), t, pan=0.5)
        # --- Rhodes stabs
        for hb in EP_HITS:
            if abs((t / B) % 4 - hb) < 1e-6:
                vel = 0.55 if outro else 0.75
                for m in ch:
                    place(music, rhodes(m + 12, B * (0.9 if hb != 3.75 else 0.5), vel), t, pan=-0.35)
    # strings: bars from bar 7, swell into the drop; louder in the drop
    for bar in range(6, nb // 4 + 1):
        t = bar * 4 * B
        if t >= HIT:
            break
        root, ch = chord_at(t)
        d = min(4 * B, HIT - t) + 0.5
        place(music, pad(tuple(m + 12 for m in ch), d, 2600 if t >= DROP else 1700), t,
              0.55 if t >= DROP else 0.35)
    # drop: brass riff (syncopated) on each bar
    for bar in range(16, nb // 4 + 1):
        t = bar * 4 * B
        if t >= HERO - 1e-6:
            break
        root, ch = chord_at(t)
        top = tuple(m + 12 for m in ch[1:])
        for off, d in ((0.0, 0.28), (0.75, 0.2), (1.5, 0.4)):
            if t + off * B < HERO:
                place(brs, brass(top, d, 0.7), t + off * B)
    place(drums, crash(1.0), DROP)
    place(fx, impact(0.9), DROP)
    # transitions ride the band
    for s in E.SHOTS:
        tc, kind = s["t0"], s["tin"]
        root, ch = chord_at(tc + 0.01)
        top = tuple(m + 12 for m in ch[1:])
        if kind == "open":
            place(brs, brass(top, 0.7, 1.0), tc + 0.02)
            place(fx, impact(0.8), tc + 0.02)
            place(drums, crash(0.6), tc + 0.02)
        elif kind == "iris":
            place(brs, brass(top, 0.45, 1.0), tc)
            place(drums, crash(0.45), tc)
            place(drums, kick(0.9), tc)
        elif kind == "clock":
            place(brs, brass(top, 0.55, 0.9, fall=0.06), tc)
            for k, m in enumerate(ch + (ch[0] + 12,)):                 # Rhodes run up as the hand sweeps
                place(music, rhodes(m + 12, 0.5, 0.6), tc + k * (14 / 30) / 5, pan=-0.6 + 0.3 * k)
        elif kind == "zoom":
            place(brs, brass(top, 0.3, 1.0), tc + 5 / 30)                 # the cut inside the zoom = frame 5
            place(fx, sub(1.0, 31) * 0.8, tc + 5 / 30)
            place(drums, kick(1.0), tc + 5 / 30)
        elif kind == "cut":
            place(music, chop(GUIT[bar_idx(tc)], 1.3), tc, pan=0.2)
            place(drums, kick(0.8), tc)
    # outro / logo
    for k, m in enumerate((62, 60, 58, 55, 53, 50, 48, 46)):
        place(music, rhodes(m + 12, 0.5, 0.5), LOGO_IN - B + k * B / 8, pan=0.4 - 0.1 * k)
    final = (58, 62, 65, 69, 74)                                              # Bbmaj7 add 9
    place(brs, brass(final, 1.6, 1.3), HIT)
    place(fx, impact(1.2), HIT)
    place(drums, crash(1.0), HIT)
    place(drums, kick(1.1), HIT)
    tail = E.TOTAL - HIT
    place(music, pad((46, 58, 62, 65, 69, 74), tail + 0.3, 2400) * np.exp(-tt(tail + 0.3) * 0.2)[:, None], HIT, 1.2)
    for k, m in enumerate((70, 74, 77, 81)):
        place(music, rhodes(m, 2.2, 0.6), HIT + B / 2 + k * B / 2, pan=-0.3 + 0.2 * k)
    place(music, dbass(34, 2.5, 1.0), HIT)
    return drums, reverb(music, 1.6, 0.2), reverb(brs, 1.4, 0.18), reverb(fx, 2.4, 0.2)


def main():
    drums, music, brs, fx = build()
    drums = reverb(drums, 0.7, 0.1)
    # gentle pump on the music bus from the kick (disco sidechain)
    t = np.arange(N) / SR
    ph = (t / B) % 1
    duck = 1 - 0.22 * np.exp(-ph * 9) * ((t >= 8 * B) & (t < HIT) & ~((t >= BREAK0) & (t < DROP)))
    music *= duck[:, None]
    drums = np.tanh(drums * 0.8) / 0.8
    mix = drums * 0.6 + music * 1.0 + brs * 0.85 + fx * 0.7
    mix = hp(mix, 25)
    mix *= np.clip((E.TOTAL - t) / 0.8, 0, 1)[:, None]
    mix /= np.abs(mix).max()
    mix = np.tanh(mix * 1.4) / np.tanh(1.4) * 0.9
    wavfile.write(sys.argv[1], SR, mix.astype(np.float32))
    print("wrote", sys.argv[1], round(E.TOTAL, 2))


if __name__ == "__main__":
    main()
