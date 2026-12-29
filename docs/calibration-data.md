# Calibration data

KARP's calibration data are in [karp/data/](../karp/data/). All wavelengths are in air.

## Arc lamps

`linelists/` has the Ar I, Ne I and Kr I lines from NIST. KARP uses the lists for the lamps that
are on in the arc's header, unless you set `[wavecal] lamps`.

`wavecal/kosmos_<disperser>.json` has a rough wavelength solution for each grating, which KARP
uses as its starting point. It works at any binning. Only the blue grating has one so far.

### Adding a grating

You need a table of identified arc lines, with the detector row in the first column, the
wavelength in the second, and 1 or 0 in the sixth for whether to use the line. The third to
fifth columns can hold any number. Then run:

```bash
python scripts/make_wavecal_reference.py my_lines.txt \
    --disperser red --binning-y 1 --order 5 --lamps ARGON \
    -o karp/data/wavecal/kosmos_red.json
```

- `--disperser` must match `DISPERSR` in the frames' headers.
- `--binning-y` is the row binning of the frame the lines were measured on.

The solution can be rough, because KARP searches for shifts of up to 200 unbinned rows. Once a
reduction has worked, its `diagnostics/frame_<n>/wavecal_lines.txt` has the same columns and can
be used to make a better reference.

To try a reference without adding it to KARP, set `[wavecal] reference` to its path.

## Flux standards

`standards/` has 15 stars from HST CALSPEC:

> G191-B2B, GD 71, GD 153, HZ 2, HZ 4, HZ 43, HZ 44, Feige 34, Feige 110, BD+28 4211,
> BD+17 4708, AGK+81 266, GRW+70 5824, LDS 749B, HD 93521

KARP recognizes them by OBJNAME, ignoring case, spaces and punctuation. The accepted names are
in [index.json](../karp/data/standards/index.json).

**To add a CALSPEC star,** add it to `STANDARDS` in
[scripts/fetch_calspec.py](../scripts/fetch_calspec.py) and run that script.

**To use any other star,** give its OBJNAME and a file of wavelength (Å) and flux
(erg s⁻¹ cm⁻² Å⁻¹). A third column can give the resolution (FWHM in Å); without it, KARP assumes
that of CALSPEC.

```toml
[fluxcal]
standard = "MY STAR"
reference = "my_star.txt"
```

## Extinction

`extinction/apo.txt` is the APO curve. To use another, set `[fluxcal] extinction` to a file of
wavelength (Å) and extinction (mag per airmass).

## Masks

`masks/` lists the regions left out of the two spline fits, as a center and half-width in Å:

- `stellar.txt`, for the continuum: the Balmer lines, Ca II H and K, Na D and telluric O₂
- `standard.txt`, for the sensitivity function: hydrogen, helium and Ca II lines, and telluric
  bands

In `[normalization]` or `[fluxcal]`, set `mask` to your own file, or to `"none"`. To add regions
to the default, use `extra_mask`, which takes start and end wavelengths:

```toml
[normalization]
extra_mask = [[4800, 4920], [4290, 4390]]
```

## References

- **Arc line lists:** Kramida, A., Ralchenko, Yu., Reader, J. & NIST ASD Team, NIST Atomic
  Spectra Database, https://physics.nist.gov/asd, doi:10.18434/T4W30F; retrieved 2026-11-13.
- **Flux standards:** the HST [CALSPEC](https://archive.stsci.edu/hlsps/reference-atlases/cdbs/current_calspec/)
  database; Bohlin, Gordon & Tremblay 2014, PASP 126, 711; Bohlin, Hubeny & Rauch 2020, AJ 160,
  21. Converted from vacuum to air with the formula of Morton 2000, ApJS 130, 403. Each file's
  header names the CALSPEC file it came from.
- **APO extinction curve:** prepared by J. R. A. Davenport (2015, not a journal publication) and
  distributed with [pykosmos](https://github.com/jradavenport/pykosmos) under the
  [MIT license](../karp/data/extinction/LICENSE-pykosmos.txt).
- **Wavelength reference and masks:** made for KARP.
- **Optimal extraction:** Horne 1986, PASP 98, 609.
- **Cosmic-ray cleaning:** L.A.Cosmic, van Dokkum 2001, PASP 113, 1420, through
  [astroscrappy](https://github.com/astropy/astroscrappy) and
  [ccdproc](https://github.com/astropy/ccdproc).
