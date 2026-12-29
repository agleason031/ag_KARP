"""
The sound KARP plays when it finishes ([output] sound = true): a fish breaking the surface.

It is synthesized, so there is no audio file to ship. Two things make water sound like
water: spray, which is noise that fades and dulls quickly, and air bubbles, which ring
like small bells whose pitch rises as they close. The fish breaches (light spray and a
"bloop"), falls back (a bigger splash and a deeper bloop), and droplets follow.

    python -m karp.sound     # hear it
"""
import numpy as np
from scipy.signal import butter, sosfilt

SAMPLE_RATE = 44100
DURATION = 1.4 # seconds


def _bubble(f_start, f_end, decay, sample_rate, attack=0.002):
    """An air bubble: a tone rising from f_start to f_end (Hz) while it fades (attack, decay in s)."""
    t = np.arange(int(6 * decay * sample_rate)) / sample_rate
    freq = f_end + (f_start - f_end) * np.exp(-t / (1.5 * decay))
    swell = 1 - np.exp(-t / attack) # no click at the start
    return swell * np.exp(-t / decay) * np.sin(2 * np.pi * np.cumsum(freq) / sample_rate)


def _spray(rng, decay, sample_rate, attack=0.006, brightness=0.6):
    """
    Spray: bright noise that fades quickly over duller noise that lasts longer (decay in s).
    attack (s) is how gradually it swells: loud noise that starts at once sounds like a gunshot.
    """
    t = np.arange(int(6 * decay * sample_rate)) / sample_rate
    out = np.zeros(len(t))
    for low, high, level, length in ((300, 1500, 1.0, decay), (1500, 7000, brightness, 0.4 * decay)):
        band = sosfilt(butter(2, (low, high), "bandpass", fs=sample_rate, output="sos"), rng.normal(size=len(t)))
        out += level * band / band.std() * np.exp(-t / length)
    return (1 - np.exp(-t / attack)) ** 2 * out


def splash(sample_rate=SAMPLE_RATE):
    """The fish's splash: samples between -1 and 1. The same every time (fixed random seed)."""
    rng = np.random.default_rng(777)
    out = np.zeros(int(DURATION * sample_rate))

    def add(start, level, sound):
        i = int(start * sample_rate)
        n = min(len(sound), len(out) - i)
        out[i:i + n] += level * sound[:n]

    # Breaking the surface
    add(0.00, 0.10, _spray(rng, 0.06, sample_rate))
    add(0.02, 0.55, _bubble(280, 620, 0.05, sample_rate))
    # Falling back in: a soft swell of water, a deep bloop, and the bubbles it drags under
    add(0.34, 0.12, _spray(rng, 0.16, sample_rate, attack=0.05, brightness=0.2))
    add(0.38, 0.75, _bubble(170, 420, 0.08, sample_rate, attack=0.03))
    for start in rng.uniform(0.44, 0.70, 9):
        pitch = rng.uniform(350, 900)
        add(start, rng.uniform(0.10, 0.25), _bubble(pitch, 1.6 * pitch, rng.uniform(0.02, 0.04), sample_rate))
    # Droplets, fainter with time
    for start in np.sort(rng.uniform(0.55, 1.25, 12)):
        pitch = rng.uniform(800, 2200)
        add(start, 0.22 * np.exp(-(start - 0.55) / 0.4), _bubble(pitch, 1.5 * pitch, rng.uniform(0.008, 0.02), sample_rate))

    fade = int(0.05 * sample_rate)
    out[-fade:] *= np.linspace(1, 0, fade)
    return 0.8 * out / np.abs(out).max()


def play_finish_sound():
    """Play the splash and wait for it to finish."""
    import pygame # Imported here so pygame only touches the audio device when sound is on

    pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=1, allowedchanges=0)
    pygame.mixer.Sound(buffer=np.int16(splash() * 32767).tobytes()).play()
    pygame.time.delay(int(DURATION * 1000) + 100)


if __name__ == "__main__":
    play_finish_sound()
