"""Score for v4 "BLUEPRINT": 110 BPM, D Hijaz (phrygian dominant).
Karplus-Strong oud lines, ney-like breathy lead, darbuka (doum/tek/ka) in maqsum, riq jingles, frame drum,
drone, sub. Transitions are carried by the music: oud runs land on scan reveals, darbuka rolls on slides,
doum accents on cuts, frame-drum + sub hits on section downbeats. No whooshes.
usage: python3 render_audio.py OUT.wav"""
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, lfilter, sosfilt

import edit as E

SR = 48000
N = int(E.TOTAL * SR)
B = E.BEAT
rng = np.random.default_rng(44)

# D Hijaz: D Eb F# G A Bb C
SCALE = [0, 1, 4, 5, 7, 8, 10]
ROOT = 50  # D3


def deg(d, octave=0):
    o, k = divmod(d, 7)
    return ROOT + 12 * (o + octave) + SCALE[k]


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
    ir = lp(ir, 6500)
    ir /= np.sqrt((ir ** 2).sum(0))
    if x.ndim == 1:
        x = np.stack([x, x], 1)
    y = np.stack([fftconvolve(x[:, c], ir[:, c])[: len(x)] for c in range(2)], 1)
    return x * (1 - wet) + y * wet


# ---------------------------------------------------------------- instruments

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


def oud(m, d=1.2, vel=0.8):
    f = mtof(m)
    s = ks(f, d, 0.995, 0.45) + 0.8 * ks(f * 1.003, d, 0.994, 0.4)
    t = tt(d)
    s = s * np.minimum(1, t / 0.002)
    body = bp(s, 180, 3500)
    return body * vel * 0.32


def ney(ms_times, total, base_t=0.0):
    """Breathy flute lead: list of (t, midi, dur)."""
    t = tt(total)
    out = np.zeros(len(t))
    for (st, m, d) in ms_times:
        i0, i1 = int((st - base_t) * SR), int((st - base_t + d) * SR)
        i1 = min(i1, len(t))
        if i0 >= i1:
            continue
        tl = np.arange(i1 - i0) / SR
        f = mtof(m) * (1 + 0.006 * np.sin(2 * np.pi * 5.3 * tl) * np.minimum(1, tl / 0.4))
        # slide in from a semitone below
        f = f * (1 - 0.03 * np.exp(-tl * 18))
        ph = 2 * np.pi * np.cumsum(f) / SR
        tone = np.sin(ph) + 0.25 * np.sin(2 * ph) + 0.1 * np.sin(3 * ph)
        env = np.minimum(1, tl / 0.12) * np.minimum(1, (d - tl) / 0.2)
        out[i0:i1] += tone * env * 0.16
    breath = bp(rng.standard_normal(len(t)), 900, 4000) * 0.02 * (np.abs(out) > 0.001)
    return out + breath


def doum(g=1.0):
    t = tt(0.6)
    f = 70 + 60 * np.exp(-t * 30)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 7)
    return np.tanh(s * 1.4) * 0.6 * g


def tek(g=1.0):
    t = tt(0.12)
    s = np.sin(2 * np.pi * 1150 * t) * np.exp(-t * 60) + bp(rng.standard_normal(len(t)), 2000, 9000) * np.exp(-t * 80) * 0.5
    return s * 0.28 * g


def ka(g=1.0):
    return tek(0.55 * g)


def riq():
    t = tt(0.09)
    s = bp(rng.standard_normal(len(t)), 5500, 12000) * np.exp(-t * 55)
    s += sum(np.sin(2 * np.pi * f * t) for f in (6100, 7400, 8900)) * np.exp(-t * 40) * 0.1
    return s * 0.12


def frame_drum(g=1.0):
    t = tt(1.6)
    f = 46 + 40 * np.exp(-t * 14)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 3.2)
    buzz = bp(rng.standard_normal(len(t)), 300, 2500) * np.exp(-t * 12) * 0.3
    return np.tanh((s + buzz) * 1.5) * 0.85 * g


def sub(d=1.8):
    t = tt(d)
    f = 40 * np.exp(-t * 0.8) + 30
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 2.0) * 0.7


def drone(d, ms=(38, 45, 50)):
    t = tt(d)
    s = np.zeros(len(t))
    for m in ms:
        for det in (-0.06, 0.06):
            ph = (np.cumsum(np.full(len(t), mtof(m + det))) / SR + rng.random()) % 1
            s += 2 * ph - 1
    cut = 500 + 300 * np.sin(2 * np.pi * 0.15 * t)
    s = lp(s, 700) * 0.7 + lp(s, 1400) * 0.3 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.11 * t))
    env = np.minimum(1, t / 1.0) * np.minimum(1, (d - t) / 1.0)
    return s * env * 0.05


def strings_chord(ms, d=2.0):
    t = tt(d)
    s = np.zeros(len(t))
    for m in ms:
        for det in (-0.08, 0.0, 0.08):
            ph = (np.cumsum(np.full(len(t), mtof(m + det))) / SR + rng.random()) % 1
            s += 2 * ph - 1
    env = np.minimum(1, t / 0.015) * np.exp(-t * 1.2)
    return lp(s * env, 1800) * 0.05


# ---------------------------------------------------------------- arrangement

SECT = [b * B for b in E.SECTION_BEATS]
OUTRO = SECT[-1]
HIT = E.LOGO_HIT
CUT_KIND = {s["t0"]: s["tin"] for s in E.SHOTS[1:]}
RIFF = [0, 1, 2, 1, 0, -1, 0, 2, 3, 2, 1, 2, 4, 3, 2, 1]  # 8ths, degrees


def music():
    pl = buf()  # plucked
    perc = buf()
    pad = buf()
    lead = buf()
    # drone throughout, swelling into the outro
    place(pad, drone(E.TOTAL + 0.5), 0.0, 1.0)
    # intro: oud single notes + ney phrase
    for k, (b, d_) in enumerate(((0, 4), (1.5, 2), (2, 1), (3, 0), (3.5, -1), (4, 0), (6, 2), (7, 4))):
        place(pl, oud(deg(d_, 1), 1.6, 0.6), b * B, pan=-0.3 + 0.1 * k)
    phrase = [(0.5 * B, deg(4, 1), 1.4 * B), (2 * B, deg(5, 1), 0.9 * B), (3 * B, deg(4, 1), 0.9 * B),
              (4 * B, deg(2, 1), 1.8 * B), (6 * B, deg(1, 1), 0.9 * B), (7 * B, deg(0, 1), 1.0 * B)]
    place(lead, ney(phrase, 8 * B + 0.5), 0.0, 1.0)
    place(perc, frame_drum(0.8), E.TITLE_LOCK)
    place(perc, sub(1.4), E.TITLE_LOCK, 0.6)
    # roll into the first section
    for k in range(8):
        place(perc, tek(0.4 + 0.08 * k), 7 * B + k * B / 8, pan=0.2)

    # main groove: maqsum D T . T D . T .  (8ths), riq 16ths after section 2
    t = SECT[0]
    i8 = 0
    while t < OUTRO - 1e-6:
        pos = i8 % 8
        full = t >= SECT[1]
        if pos in (0, 4):
            place(perc, doum(1.0 if pos == 0 else 0.8), t)
        if pos in (1, 3, 6):
            place(perc, tek(0.9 if pos == 6 else 0.7), t, pan=0.25)
        if pos in (2, 5, 7) and full:
            place(perc, ka(0.6), t, pan=-0.25)
        if full:
            for s16 in range(2):
                place(perc, riq(), t + s16 * B / 4, 0.8 if s16 == 0 else 0.5, pan=0.5)
        # oud riff (octave up once the machines section starts)
        oc = 1 if full else 0
        m = deg(RIFF[i8 % 16], oc)
        place(pl, oud(m, 0.6, 0.55 + 0.15 * (pos == 0)), t, pan=-0.35)
        # bass doubling on downbeats
        if pos == 0:
            place(pl, oud(deg(0, -1), 1.0, 0.7), t, pan=0.0)
        i8 += 1
        t += B / 2
    # ney melody over the tray section
    mel = [(32, 4, 1.5), (33.5, 5, 0.5), (34, 4, 1.0), (35, 2, 1.0), (36, 3, 1.5), (37.5, 2, 0.5),
           (38, 1, 1.0), (39, 0, 1.0), (40, 4, 1.0), (41, 5, 1.0), (42, 6, 1.0), (43, 7, 1.0)]
    place(lead, ney([(b * B, deg(d_, 1), du * B) for b, d_, du in mel], E.TOTAL), 0.0, 1.0)

    # transition design (musical)
    for tc, kind in CUT_KIND.items():
        if tc in SECT:
            continue
        if kind == "scan":  # oud run up the maqam landing on the reveal
            for k in range(8):
                place(pl, oud(deg(k, 1), 0.5, 0.45 + 0.04 * k), tc - B + k * B / 8, pan=-0.5 + k * 0.12)
            place(pl, oud(deg(7, 1), 1.2, 0.8), tc, pan=0.3)
        elif kind == "slide":  # darbuka roll
            for k in range(8):
                place(perc, tek(0.35 + 0.08 * k), tc - B + k * B / 8, pan=0.3)
            place(perc, doum(1.1), tc)
        elif kind == "cut":
            place(perc, doum(0.9), tc)
            place(perc, tek(0.8), tc + 0.01, pan=0.3)
    # section hits
    for k, tc in enumerate(SECT[:-1]):
        place(perc, frame_drum(1.1), tc)
        place(perc, sub(1.6), tc, 0.8)
        place(pl, strings_chord((deg(0, -1), deg(2, -1), deg(4, -1), deg(1, 0)), 2.0), tc, 1.6)
    # build into the outro: oud tremolo + darbuka crescendo
    for k in range(16):
        tb = OUTRO - 2 * B + k * B / 8
        place(perc, tek(0.3 + 0.05 * k), tb, pan=0.3)
        place(pl, oud(deg(4, 1), 0.3, 0.3 + 0.03 * k), tb, pan=-0.3)
    place(perc, frame_drum(1.0), OUTRO)
    place(lead, ney([(OUTRO + 0.2, deg(4, 1), 1.5), (OUTRO + 1.8, deg(2, 1), 0.8)], E.TOTAL), 0.0, 1.0)
    # logo hit: everything on the downbeat
    place(perc, frame_drum(1.5), HIT)
    place(perc, sub(3.0), HIT, 1.0)
    place(pl, strings_chord((deg(0, -1), deg(4, -1), deg(0, 0), deg(2, 0), deg(1, 1)), 3.5), HIT, 2.2)
    for k, d_ in enumerate((0, 2, 4, 7)):
        place(pl, oud(deg(d_, 0), 2.5, 0.8), HIT + k * 0.018, pan=-0.3 + 0.2 * k)
    return reverb(pl, 1.8, 0.28) * 1.2, reverb(perc, 1.2, 0.18), reverb(pad, 2.5, 0.3) * 1.6, reverb(lead, 2.4, 0.35) * 1.3


def main():
    pl, perc, pad, lead = music()
    for n_, x in (("pluck", pl), ("perc", perc), ("pad", pad), ("lead", lead)):
        print(n_, "rms %.4f" % np.sqrt((x ** 2).mean()))
    perc = np.tanh(perc * 0.9) / 0.9
    mix = pl * 1.8 + perc * 0.55 + pad * 0.9 + lead * 1.0
    t = np.arange(N) / SR
    mix = hp(mix, 28)
    mix *= np.clip((E.TOTAL - t) / 0.8, 0, 1)[:, None]
    mix /= np.abs(mix).max()
    mix = np.tanh(mix * 1.4) / np.tanh(1.4) * 0.9
    wavfile.write(sys.argv[1], SR, mix.astype(np.float32))
    print("wrote", sys.argv[1], round(E.TOTAL, 2))


if __name__ == "__main__":
    main()
