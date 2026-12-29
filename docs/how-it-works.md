# How KARP works

```
raw frames ─► sort by header ─► overscan, bias, flat ─► amplifier step ─► cosmic rays
          ─► trace ─► extraction ─► wavelength calibration ─► per-frame spectra
          ─► scale + combine ─► [optional] continuum normalization
                            └─► [optional] flux calibration
```

In KOSMOS frames, the dispersion runs along the detector rows and the slit runs along the
columns. How frames are sorted is described in [Using KARP](usage.md#how-frames-are-matched).
The section names in brackets below are sections of the [configuration](configuration.md).

## Overscan, bias and flat

`[detector]`, `[flat]`

**Overscan.** For each amplifier, KARP takes the median of the overscan columns in each row and
fits it along the rows with a 3rd-order polynomial. It subtracts the fit, multiplies by that
amplifier's gain to get electrons, and trims the overscan. The first 10 overscan columns are
left out because charge trails into them.

**Bias.** The master bias is the median of the bias frames, with 5σ clipping.

**Flat.** Each flat is bias-subtracted and scaled by its median, and the flats are combined with
a median. Dividing the result by a copy smoothed over 5×5 pixels leaves only the differences in
response from pixel to pixel.

The grating's zeroth order crosses the flat-lamp frames as a bright band. The smoothing can't
follow its sharp edges, so it would leave a false feature in every spectrum. KARP finds bands
more than 2% brighter than the rows around them and sets the flat to 1 there.

## Amplifier step

`[detector] level_amps`

After the overscan and bias are subtracted, the sky still drops sharply where the two
amplifiers meet (unbinned column 1024). The second amplifier reads low by an amount that grows
with the sky level: about 10 e⁻ per pixel for a sky of 45 e⁻, and 30 e⁻ for a sky of 170 e⁻ (at
2×2 binning).

This matters because targets usually sit close to that column, so one of the background windows
crosses the step. The sky under the star would then be underestimated and the star would come
out too bright. On the test night, the faintest targets were about 10% too bright, and up to
40% in the blue.

KARP measures and removes the step in each frame:

1. In each row, it compares the median sky in 40 unbinned columns on each side of the boundary,
   leaving out columns near a star.
2. One row is noisy, so it groups rows by sky level and takes the median step in each group.
   This gives the step as a smooth function of sky level.
3. It subtracts that function from the second amplifier.

The log gives the median step in each frame. If a star covers the boundary, the step can't be
measured; KARP logs a warning and leaves the frame as it is.

## Cosmic rays

`[cosmic_rays]`

KARP cleans each science frame with L.A.Cosmic (van Dokkum 2001), which finds features sharper
than the instrument can produce. Night-sky lines also have sharp edges, so KARP gives the
algorithm an estimate of the local sky: a running median along each row over 201 unbinned
columns, much wider than a star. Without it, parts of bright sky lines are removed as cosmic
rays, which leaves false features in the spectrum.

Cosmic rays that are missed can still be rejected during the extraction and the combination.

## Trace

`[trace]`

The trace is the star's column in every row.

1. KARP finds the stars in the slit from the median profile of the middle half of the rows, and
   [chooses one](usage.md#choosing-the-star-in-the-slit).
2. It follows that star outward from the middle of the frame in blocks of 100 unbinned rows,
   looking within 20 unbinned columns of its last position.
3. It fits a Gaussian to the star in every row.
4. It fits a 3rd-order polynomial to the Gaussian centers, with 3σ clipping.

## Extraction

`[extraction]`

**Sky.** In each row, KARP fits a straight line to the background windows on both sides of the
star, with 3σ clipping, and evaluates it under the aperture. By default the aperture is 10″
wide, with a 10″ gap and a 13″ window on each side.

**Optimal extraction** (the default) follows Horne (1986). Pixels are weighted by how much of
the star's light they should contain, which reduces the noise for faint stars. The star's
profile is measured from the data and averaged over 101 unbinned rows. Pixels more than 5σ from
the profile are left out, one at a time.

**Boxcar extraction** adds up the sky-subtracted flux in the aperture, counting the pixels at
its edges in proportion to how much of them is inside.

Errors come from the photon noise and read noise in each pixel, carried through the flat, plus
the uncertainty of the sky fit.

## Wavelength calibration

`[wavecal]`

**Making the arc.** Arcs with the same lamps are combined with a median, and different lamps are
then added together. The arc spectrum is extracted along each science frame's own trace.

**Finding lines.** Each line is centered with a Gaussian fit, taking its neighbors into account.
KARP leaves out lines whose centers can't be trusted: those much wider or narrower than a
typical line, and those on the wing of a line more than three times as bright.

**Identifying lines.** KARP starts from a stored [reference solution](calibration-data.md#arc-lamps)
for the grating. It tries shifts of up to 200 unbinned rows and stretches of up to 2%, and keeps
the combination that lines up best with the NIST line list. Lines that are blended in the list
are left out.

**Fitting.** A polynomial is fit to the matched lines with 3σ clipping. The lines are matched
again with the new fit until nothing changes. By default, KARP tries orders 2 to 6 and keeps the
one that best predicts each line from the others.

If the final RMS is above 15 km/s, the lines were probably misidentified, and KARP stops with an
error for that object.

**Heliocentric correction.** Each frame's wavelengths are corrected for the Earth's motion at
the middle of its exposure.

### Flexure

The spectrograph bends slightly as the telescope moves, so an arc taken at another position can
be offset from the science frame. KARP measures the night-sky lines at 5577, 6300 and 6364 Å
and compares them with the arc solution. `[wavecal] flexure` says what to do next:

| Value | Effect |
|---|---|
| `"report"` (default) | The offset is written to the log, and the wavelengths are unchanged |
| `"correct"` | The median offset of the lines is subtracted from the wavelengths |
| `"off"` | The lines aren't measured |

The correction is one shift for the whole spectrum. It is most reliable when at least two sky
lines are detected; the log lists them.

## Combining frames

`[combine]`

1. The frame with the highest S/N becomes the reference.
2. The others are interpolated onto its wavelengths and scaled to it. The scale is a 2nd-order
   polynomial in wavelength, which allows for losses that change with color.
3. The frames are averaged, weighted by their errors. Where at least three frames have data,
   values more than 5σ from their median are left out.

A plain mean and a median are also available. With only two frames, KARP can't tell which one is
wrong, so nothing is rejected.

The log gives the S/N per pixel at 5500 Å and in bands across the spectrum, as the median of
`Flux/Sigma`.

## Flux calibration

`[fluxcal]`

**Measuring the sensitivity.** The standard's combined spectrum is divided by the exposure time
and pixel width, and corrected for extinction at the airmass in the middle of the exposure.
Comparing this count rate, $C$, with the star's tabulated flux, $F$, gives the sensitivity:

$$S = 2.5 \log_{10}(C / F)$$

Two things are matched before the comparison:

- **Resolution.** The CALSPEC spectra are usually less sharp than KOSMOS. At each wavelength,
  the sharper spectrum is smoothed to match the other.
- **Wavelength.** KARP fits the offset that best lines up the standard's absorption lines with
  the table, and removes it for this comparison only. The offset is in the log, and is a useful
  check of the wavelength calibration.

**Fitting it.** The sensitivity is fit with a cubic spline with knots about every 250 Å. The
standard's line cores and the telluric bands are left out.

**Applying it.** Each object's count rate is corrected for extinction at its own airmass and
divided by the sensitivity. The science spectrum is never smoothed. Beyond the range of the
fit, the sensitivity is extended in a straight line for up to 100 Å, and those pixels get mask
value 8. With the blue grating, this usually includes Hα.

Telluric absorption isn't corrected. The absolute flux depends on how well slit losses and
transparency match between the standard and the target.

## Continuum normalization

`[normalization]`

The continuum is a cubic spline with knots about every 150 Å. The fit leaves out:

- masked regions: the Balmer lines, Ca II H and K, Na D and the telluric O₂ bands
- pixels more than 2σ below the continuum, which are probably absorption
- pixels more than 3σ above it, which are probably emission or cosmic rays

Broad lines, such as those of a DA white dwarf, can extend beyond the default mask. The
continuum then dips into their wings and makes them look too shallow. Check `continuum.png`, and
widen the mask with `extra_mask` if needed.
