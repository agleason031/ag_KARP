"""The sky step between the amplifiers, and night-sky lines in the cosmic-ray cleaning."""
import numpy as np
import pytest

from karp.calibration import amplifier_edges, clean_cosmic_rays, level_amplifiers
from karp.extract import extract, variance_image

N_ROWS, N_COLS, EDGE = 600, 300, 150
STAR_COL, STAR, READNOISE = 114.0, 2500.0, 5.7
SKY_LINES = {150: 5000.0, 300: 1500.0, 450: 800.0}  # row: peak (e-)


def true_step(sky):
    """How far the second amplifier reads low, as on KOSMOS."""
    return -2.2 * sky ** 0.52


@pytest.fixture(scope="module")
def frame():
    """A faint star whose right background window crosses the amplifier boundary."""
    rng = np.random.default_rng(3)
    rows, cols = np.arange(N_ROWS), np.arange(N_COLS)
    sky = np.linspace(50.0, 200.0, N_ROWS)
    for row, peak in SKY_LINES.items():
        sky = sky + peak * np.exp(-(rows - row) ** 2 / (2 * 1.2 ** 2))
    prof = np.exp(-(cols - STAR_COL) ** 2 / (2 * 1.5 ** 2))
    model = sky[:, None] + STAR * prof / prof.sum()
    image = rng.poisson(model) + rng.normal(0, READNOISE, model.shape)
    image[:, EDGE:] += true_step(sky)[:, None]
    return image, sky


def star_flux(image):
    one = np.ones_like(image)
    res = extract(image, variance_image(image, one, READNOISE), one, np.full(N_ROWS, STAR_COL), 9, 19, 25,
                  READNOISE, method="optimal", profile_window=51)
    return res["flux"], np.sqrt(res["var"])


def test_amplifier_edges():
    assert amplifier_edges({"amp_data": [[0, 512], [512, 1024]]}) == [512]
    assert amplifier_edges({"amp_data": [[0, 1024]]}) == []


def test_levelling_removes_the_flux_bias(frame):
    image, sky = frame
    levelled, steps = level_amplifiers(image, [EDGE], [STAR_COL])
    assert steps[EDGE] == pytest.approx(np.median(true_step(sky)), abs=1.5)
    assert np.array_equal(levelled[:, :EDGE], image[:, :EDGE])
    assert np.median(star_flux(image)[0]) > 1.04 * STAR  # the bias this step is for
    flux, sigma = star_flux(levelled)
    assert np.median(flux) == pytest.approx(STAR, rel=0.01)
    assert abs(np.median((flux - STAR) / sigma)) < 0.25


def test_levelling_needs_clear_sky_at_the_boundary(frame):
    image, _ = frame
    levelled, steps = level_amplifiers(image, [EDGE], [EDGE - 8])
    assert steps == {EDGE: None}
    assert np.array_equal(levelled, image)


def test_cosmic_ray_cleaning_leaves_sky_lines(frame):
    image = level_amplifiers(frame[0], [EDGE], [STAR_COL])[0]
    hits = [(60, 40), (220, 115), (380, 200), (520, 90)]
    for r, c in hits:
        image[r, c] += 3000.0
    cleaned, mask = clean_cosmic_rays(image, 4.5, READNOISE, 150000.0)
    assert all(mask[r, c] and cleaned[r, c] < image[r, c] - 2500 for r, c in hits)
    for row in SKY_LINES:
        assert mask[row - 4:row + 5].sum() < 5
