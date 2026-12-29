# Output

Each object gets its own folder, `<output_dir>/<object>/`.

```
<object>_<n>_extracted.fits     the spectrum from frame n
<object>_combined.fits/.png     the combined spectrum
<object>_normalized.fits/.png   continuum-normalized (if [steps] normalize)
<object>_fluxed.fits/.png       flux-calibrated (if a standard was observed)
KARP_log.txt                    full log of the last run
KARP_run_info.txt               the frames and settings used
trace_choice.json               the star chosen with --pick
calib/                          master bias, final flat and sensitivity function
diagnostics/                    plots for checking the reduction
```

The master bias and flat are only written when there are flats. They are reused until the input
frames or the `[detector]` or `[flat]` settings change.

## Spectra

The spectra are FITS tables. Wavelengths (`Lam`) are in Å, in air, and heliocentric.

| File | Columns | Units of `Flux` and `Sigma` |
|---|---|---|
| `_<n>_extracted` | `Lam`, `Flux`, `Sigma`, `Sky`, `Row` | electrons per pixel |
| `_combined` | `Lam`, `Flux`, `Sigma`, `Mask` | electrons per pixel, on the reference frame's scale |
| `_normalized` | `Lam`, `Flux`, `Sigma`, `Continuum`, `Mask`, `ContFit` | relative to the continuum |
| `_fluxed` | `Lam`, `Flux`, `Sigma`, `Mask` | erg s⁻¹ cm⁻² Å⁻¹ |

`Sky` is the sky under the aperture, `Row` is the detector row, and `ContFit` is 1 where a pixel
was used in the continuum fit.

`Sigma` includes photon noise, read noise and the uncertainty of the sky fit. It doesn't
include uncertainties in the sensitivity function or the wavelength solution.

To read a spectrum and leave out pixels without data:

```python
from astropy.table import Table

t = Table.read("reductions/my_target/my_target_fluxed.fits")
t = t[(t["Mask"] & 2) == 0]
```

### Mask bits

The mask is a sum of these values, so one pixel can have several.

| Value | Meaning |
|---|---|
| 1 | Normalized flux above the `[normalization]` clip thresholds; the flux is unchanged |
| 2 | No data |
| 4 | At least one frame was rejected here as an outlier; the other frames were used |
| 8 | Flux calibration extrapolated beyond the fitted range |

### Header keywords

| File | Keywords |
|---|---|
| `_extracted` | `EXTRACT` (method), `VHELIO` (km/s, applied), `WAVERMS` (arc fit, km/s), `FLEXURE` (Å subtracted), `ARCFWHM` (Å) |
| `_combined` | `SCINUMS` (frames used), `REFFRAME`, `SCALE`, `COMBINE`, `REJSIG`, `NREJECT`, `SNR5500` |
| `_normalized` | `KNOTSPAC`, `LOWREJ`, `HIGHREJ` |
| `_fluxed` | `STANDARD`, `REFFILE`, `REFFRAME`, `EXPTIME`, `AIRMASS`, `SENSRMS` (mag) |

### Sensitivity function

A standard's folder also has `calib/<object>_sensfunc.fits`, with the measured and fitted
sensitivity (`Sens` and `SensFit`, in mag), the pixels used in the fit and the tabulated flux.

## Diagnostic plots

| In `diagnostics/` | Shows |
|---|---|
| `frames.png` | each frame divided by the combined spectrum |
| `continuum.png` | the continuum fit |
| `sensfunc.png` | the sensitivity fit and its residuals (standards only) |
| `frame_<n>/slit.png` | the stars in the slit, and the one traced |
| `frame_<n>/trace.png` | the trace fit, its residuals and the profile width |
| `frame_<n>/wavecal.png` | the arc with its identified lines, and the residuals |
| `frame_<n>/wavecal_lines.txt` | every matched arc line, for checking by eye |
| `frame_<n>/spectrum.png` | the frame's flux, error and sky |

`[output] verbose = true` adds an image of each frame with its extraction windows, cuts across
the slit, and images of the master bias and flat.

See also [Known limitations](limitations.md).
