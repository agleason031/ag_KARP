"""The splash KARP plays when it finishes."""
import numpy as np

from karp.sound import DURATION, SAMPLE_RATE, splash


def test_splash_is_clean_audio():
    s = splash()
    assert len(s) == int(DURATION * SAMPLE_RATE)
    assert np.isfinite(s).all()
    assert 0.5 < np.abs(s).max() < 1 # audible, and no clipping
    assert abs(s[0]) < 0.01 and abs(s[-1]) < 0.01 # no clicks at the ends
    assert np.array_equal(s, splash())
