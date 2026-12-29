# Configuration

KARP is configured with a [TOML](https://toml.io) file.
[example_config.toml](../example_config.toml) lists every setting with its default and a short
explanation. Only `raw_dir` and `output_dir` in `[paths]` are required, so you can delete
anything you don't change. An unknown setting, or a value of the wrong type, stops KARP before
it reduces anything.

The settings used in each run are saved in the object's `KARP_run_info.txt`.

## Common changes

| To do this | Set |
|---|---|
| Reduce only some objects | `[frames] objects = ["my_target"]` |
| Leave out a bad frame | `[frames] exclude = [34]` |
| Trace a particular star | `[trace.cols]`, or run with [`--pick`](usage.md#choosing-the-star-in-the-slit) |
| Correct wavelengths for flexure | `[wavecal] flexure = "correct"` ([details](how-it-works.md#flexure)) |
| Skip the continuum normalization | `[steps] normalize = false` |
| Use a simple aperture sum | `[extraction] method = "boxcar"` |
| Change the aperture or sky windows | `[extraction] aperture_arcsec`, `buffer_arcsec`, `background_arcsec` |
| Mask broad lines in the continuum fit | `[normalization] extra_mask = [[4800, 4920]]` |
| See the effect of each frame on the S/N | `[combine] jackknife = true` |
| Get more plots and intermediate files | `[output] verbose = true` |
| Hear a fish splash when KARP finishes | `[output] sound = true` (needs `pygame`) |

## Units and binning

One configuration works at any binning, because sizes are given in physical or unbinned units:

| Setting | Unit |
|---|---|
| `[extraction] aperture_arcsec`, `buffer_arcsec`, `background_arcsec` | arcsec along the slit |
| `[trace] col`, `cols`, `slit_center` | unbinned CCD columns |
| `[extraction] profile_window` | unbinned rows |
| `[wavecal] search`, `match_tol` | unbinned rows |
| `[flat] zeroth_pad`, and row ranges in `zeroth_order` | unbinned rows |

Widths along the slit are converted with `[detector] pixel_scale`, 0.258″ per unbinned pixel.
The log gives the aperture, sky and profile sizes in pixels. Column numbers in the log and
plots are binned.

## Detector

**Layout.** KARP finds each amplifier's data and overscan columns from the frame's header. It
uses the DSEC and BSEC sections when they fit the frame. Some KOSMOS headers give the unbinned
sections whatever the binning; KARP then computes the layout from BINX, BINY and the frame size.
KOSMOS has two amplifiers, each with 1024/BINX data columns and 50 overscan columns, which
don't bin. The log says which source was used. To set the layout by hand, give both `amp_data`
and `amp_overscan`.

**Gain and read noise.** The defaults are 0.6 e⁻/DN, from the spec sheet, and 5.7 e⁻. The flats
suggest the gain may be closer to 0.72–0.77 e⁻/DN. The gain affects the errors and the fluxes
in electrons, so check it for your data. It cancels in flux-calibrated fluxes, though not in
their errors.

**Amplifier step.** `level_amps = false` turns off the correction for
[the step in the sky level](how-it-works.md#amplifier-step) between the amplifiers.
