# KARP — KOSMOS Astronomical Reduction Pipeline

KARP reduces long-slit spectra from KOSMOS on the APO 3.5 m. Starting from a night of raw
frames, it produces a wavelength-calibrated 1D spectrum with propagated errors for each
object. It can also flux-calibrate the spectrum, if a standard star was observed, and
normalize its continuum.

- Sorts frames by their headers and matches each object with its calibrations
- Optimal or boxcar extraction, with cosmic-ray cleaning
- Automatic arc-line identification, with a night-sky line check
- Combines an object's frames, rejecting outliers
- Flux calibration against HST CALSPEC standards (optional)
- Diagnostic plots and a full log for every object

Only the blue grating has a wavelength reference so far;
[you can add others](docs/calibration-data.md#adding-a-grating).

## Installation

KARP needs Python 3.11 or later.

```bash
git clone https://github.com/agleason031/ag_KARP.git
cd ag_KARP
conda env create -f environment.yml   # creates the "ag_karp" environment
conda activate ag_karp
pip install -e .                      # optional: adds the `karp` command
```

## Quick start

1. Put your raw frames in `observations/`, with one folder per object and one for shared
   calibrations:

   ```
   observations/
     my_target/      science frames
     g191b2b/        a flux standard, if you observed one
     cals/           biases, flats and arcs
   ```

2. Copy the example configuration. It works as it is for this layout.

   ```bash
   cp example_config.toml my_night.toml
   ```

3. Check which frames KARP will use, then reduce them:

   ```bash
   python -m karp my_night.toml --list
   python -m karp my_night.toml
   ```

The results for each object are in `reductions/<object>/`. The main ones are:

| File | Contents |
|---|---|
| `<object>_combined.fits` | the combined spectrum, in electrons |
| `<object>_fluxed.fits` | the flux-calibrated spectrum, if there was a standard |
| `<object>_normalized.fits` | the continuum-normalized spectrum |
| `KARP_log.txt` | what KARP did, with any warnings |

If there are several stars in the slit, make sure KARP traced
[the right one](docs/usage.md#choosing-the-star-in-the-slit).

## Documentation

| Page | Contents |
|---|---|
| [Using KARP](docs/usage.md) | organizing frames, choosing the star, rerunning steps |
| [Configuration](docs/configuration.md) | the settings you are most likely to change |
| [Output](docs/output.md) | every file, column, mask bit and diagnostic plot |
| [How KARP works](docs/how-it-works.md) | what each step does, from raw frames to final spectra |
| [Calibration data](docs/calibration-data.md) | line lists, gratings, flux standards and masks |
| [Known limitations](docs/limitations.md) | what to watch for in the results |
| [Development](docs/development.md) | code layout and tests |

## Credits

KARP was created by Alex Gleason, based on original code by Chase L. Smith and Max Moe.

It includes arc line lists from the NIST Atomic Spectra Database, flux standards from HST
CALSPEC, and the APO extinction curve distributed with
[pykosmos](https://github.com/jradavenport/pykosmos). Please cite these as well as KARP when
they contribute to your results; the [full references](docs/calibration-data.md#references)
are in the documentation.

## Citation

If you use KARP in published work, please cite it using [CITATION.cff](CITATION.cff). GitHub's
"Cite this repository" button gives BibTeX and APA formats.

## License

BSD 3-Clause; see [LICENSE](LICENSE). The APO extinction curve is under pykosmos's
[MIT license](karp/data/extinction/LICENSE-pykosmos.txt).
