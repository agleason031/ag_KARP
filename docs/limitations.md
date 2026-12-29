# Known limitations

## Wavelengths

- **Only the blue grating has a reference solution.** You can
  [add others](calibration-data.md#adding-a-grating).
- **Flexure isn't corrected by default.** Arcs taken far from the target can be offset by 1–2 Å
  (50–100 km/s). `[wavecal] flexure = "correct"` removes a single shift, but not one that changes
  with wavelength. Arcs taken at the target's position are best.
- **The 5577 Å sky line can disagree with the 6300 and 6364 Å lines,** reading up to 0.6 Å lower.
  This was seen on two nights with different arc lamps, so it probably comes from measuring the
  sky line rather than from the arc solution. A flexure correction that relies on 5577 Å alone
  is uncertain by about that much.
- **Neon arcs haven't been tested.** Krypton has been tested on one night, with the blue grating
  and the 2.1″ slit. It has only two usable lines below 4270 Å, so adding argon or neon should
  make the blue end more reliable.

## Sky subtraction

- **The 5577 Å sky line can leave residuals of up to about 14σ,** mainly for faint targets.
  Cosmic-ray cleaning, the curvature of the line and uneven slit illumination have been ruled
  out as the main cause. In an earlier test, `[extraction] sky_order = 2` removed most of it but
  cost 6–18% in S/N.
- **The origin of the [amplifier step](how-it-works.md#amplifier-step) isn't known.** KARP
  measures and removes it, but can't do so if a star covers the boundary.

## Fluxes

- **The absolute flux is approximate.** It depends on slit losses and transparency being the
  same for the standard and the target.
- **The shape can also be affected by slit losses,** mostly in the blue. On one night, frames of
  the same target differed in color by up to about 20% at the ends of the spectrum. The combined
  spectrum takes the shape of the reference frame. `diagnostics/frames.png` is plotted after
  scaling, so it hides this; look at the range in the log's `scaled to frame` lines instead.
- **Telluric absorption isn't corrected.**
- **The first and last pixels can be wrong.** On one night, the reddest pixel was about 25% low
  in every spectrum. It isn't flagged in the mask.

## Combining frames

- **Two frames aren't enough to reject outliers.** A cosmic ray missed in one of them stays in
  the combined spectrum. Take at least three.

## Binning and slits

- KARP has been tested at 2×1 binning with the 0.87″ slit and at 2×2 with the 2.1″ slit. The
  windows used to find arc and sky lines depend on the line width in pixels, so check
  `wavecal.png` carefully for other combinations.
