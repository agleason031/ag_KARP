# Using KARP

## Running it

```bash
python -m karp my_night.toml                     # reduce every object
python -m karp my_night.toml --list              # only show the frames KARP would use
python -m karp my_night.toml --pick              # ask which star to trace, for every object
python -m karp my_night.toml --pick my_target    # ask only for this one
python -m karp --version
```

`karp my_night.toml` (after `pip install -e .`) and `python ag_KARP.py my_night.toml` do the
same thing. Relative paths in the configuration start from the folder you run KARP in.

If an object fails, KARP logs the error and carries on with the others. It lists the failures
at the end and exits with status 1.

## Organizing the raw frames

`[paths] layout` says how `raw_dir` is organized.

**`"objects"`**, used by the example configuration, has one subdirectory per object:

```
observations/
  my_target/      science frames, and any calibrations only this object should use
  g191b2b/        a flux standard, treated like any other object
  cals/           no science frames: shared calibrations
```

- The subdirectory's name becomes the name of the output folder and files.
- Subdirectories are searched recursively.
- Subdirectories without science frames, and files directly in `raw_dir`, are shared. An object
  uses them for each kind of calibration (bias, flat or arc) that it has none of itself.
- If a subdirectory holds several objects, each output is named `<subdirectory>_<OBJNAME>`.

**`"night"`**, the default if `layout` isn't set, has all the frames in `raw_dir`. Each output
is named after the frames' OBJNAME. Set `pattern = "**/*.fits"` to include subdirectories.

In both layouts, characters in a name other than letters, digits and `._+-` become `_`. An
object observed with several setups gets one output folder per setup.

## How frames are matched

KARP reads these header keywords: `IMAGETYP`, `OBJNAME`, `DISPERSR`, `SLIT`, `BINX`, `BINY`,
`DATE-OBS` and the lamps (`ARGON`, `NEON`, `KRYPTON`). Science frames with the same object and
setup (disperser, slit and binning) are reduced together, using:

| Calibration | Must match | If there are none |
|---|---|---|
| Bias | binning | the object is skipped |
| Flat | disperser, slit and binning | flat-fielding is skipped, with a warning |
| Arc | disperser, slit and binning, with a lamp on | the object is skipped |

For each combination of lamps, KARP takes the arc nearest in time and any others taken within
an hour of it. `--list` notes when the nearest arc is more than an hour from the science
frames.

Each file name must end in a frame number (`target.0061.fits` is frame 61), and numbers can't
repeat within a subdirectory (or within `raw_dir` for `"night"`). Files that aren't raw KOSMOS
frames, such as IRAF `.ms.fits` extractions, are skipped.

To override the matching, list frame numbers in `[frames]`:

```toml
[frames]
objects = ["my_target"]   # reduce only these
exclude = [34]            # never use these frames
arc = [12, 13]            # use exactly these arcs
```

With `layout = "objects"`, these numbers only refer to frames in an object's own subdirectory.
They can't select or exclude shared calibrations; move the files instead. If you list `bias`,
`flat` or `arc` frames, also set `objects` to the object they belong to.

## Choosing the star in the slit

A long slit often holds more than one star. KARP lists the stars it finds in the log and plots
them in `diagnostics/frame_<n>/slit.png`. By default it traces the one nearest the slit center,
and logs a warning if a brighter star is also in the slit.

To choose for yourself, either set the star's column, in unbinned CCD columns:

```toml
[trace.cols]
my_target = 952
```

or run with `--pick`. KARP then lists the stars in the object's first frame and waits for an
answer:

- a number from the list
- `c<column>` for any binned column, such as `c476`
- Enter to keep KARP's choice

A pick is used for all of the object's frames and saved in `trace_choice.json` in its output
folder, so later runs reuse it. Delete that file to forget it.

When there is more than one instruction, KARP uses the first of these:

1. `--pick`
2. `[trace] cols` for that object
3. the saved pick
4. `[trace] col`, one column for every object
5. `[trace] select`: `"center"` (the default) or `"brightest"`

`[trace] slit_center` moves the slit center used by `"center"`. The default is the middle of
the frame.

## Flux calibration

Observe a [standard that KARP knows](calibration-data.md#flux-standards) with the same
disperser, slit and binning as your targets, and give it its own folder. KARP recognizes it by
its OBJNAME, reduces it first and applies it to every object with that setup. If there are
several standards, each object uses the one nearest in time. Objects without a matching
standard aren't flux-calibrated.

## Rerunning only some steps

Each step in `[steps]` can be turned on or off. The later steps read the earlier output from
disk, so you can change the combination, normalization or flux calibration without extracting
the spectra again:

```toml
[steps]
reduce = false      # keep the extracted spectra
combine = true
normalize = true
fluxcal = true
```

The science frames must still be there, because KARP reads their headers. The biases, flats
and arcs aren't needed.

**Turning a step off leaves its old output in place.** For example, if you reduce again with
`normalize = false`, an existing `<object>_normalized.fits` still comes from the earlier run.
