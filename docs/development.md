# Development

## Code layout

```
ag_KARP.py              thin wrapper: python ag_KARP.py config.toml
karp/                   the package
  cli.py                command line, logging, running each object (python -m karp)
  config.py             settings, defaults and checks
  discover.py           sorting frames into objects and setups from their headers
  detector.py           amplifier layout from each header, binning conversions
  observation.py        heliocentric correction, mid-exposure airmass
  calibration.py        overscan, bias, flat, amplifier step, cosmic rays, arcs
  pipeline.py           ObjectReduction: the steps for one object; OutputPaths
  trace.py              finding stars in the slit and tracing the spectrum
  extract.py            sky fit, boxcar and optimal extraction
  wavecal.py            arc line identification, wavelength solution, sky-line check
  combine.py            scaling and combining frames
  normalize.py          continuum fit
  fluxcal.py            sensitivity function and flux calibration
  regions.py            line masks and spline knots, shared by the two above
  plots.py              all plots
  sound.py              the splash played when KARP finishes
  paths.py              location of karp/data/
  data/                 line lists, wavelength references, masks, standards, extinction
scripts/                fetch_calspec.py, make_wavecal_reference.py
tests/unit/             unit tests on simulated data
tests/regression/       end-to-end test on real data
```

Each module starts with a docstring that describes its method in detail. If you change a method,
update that docstring and [How KARP works](how-it-works.md). New settings go in `DEFAULTS` in
`config.py` and in `example_config.toml`.

If you change how the master bias or flat is made, increase `CAL_VERSION` in `calibration.py` so
that saved ones are rebuilt.

## Unit tests

```bash
pip install -e ".[test]"
pytest
```

These take a few seconds and need no data. They build simulated frames, arcs and spectra with a
known answer and check that KARP recovers it. GitHub runs them on every push and pull request.

## Regression test

This runs the whole pipeline on a real data set and compares every array with a saved reference:

```bash
python tests/regression/regress.py compare
```

The raw frames aren't in git; the test expects them in `test_data/in/`. Its output goes to
`tests/regression/runs/`.

To see the effect of a setting:

```bash
python tests/regression/regress.py compare --set combine.method='"median"'
```

If a change to the results is intended, commit the code first, so that the new reference records
a clean commit. Then update the reference and commit that too:

```bash
python tests/regression/regress.py make-reference --note "why the output changed"
```
