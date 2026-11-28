# Dual-grid figure: evidence and reproduction

## Figure contract

**Question.** In the 24 recorded two-voice calls, does the observed second-frequency pairing explain peak alignment beyond the improvement expected merely from adding another harmonic grid?

**Claim.** Allowing both measured base-frequency grids reduces peak-to-grid distance for 11 of 24 calls; its mean reduction exceeds most date-matched random pairings. This is conditional evidence about measured pairings, not proof of a sound-production mechanism.

**Evidence chain and design.** A quantitative two-panel figure, 180 × 100 mm, with equal plot areas. Panel a shows every call's paired first-grid and union-grid distance (the phenomenon and its heterogeneity). Panel b shows all 3,999 within-date permutation statistics and the observed mean (the necessary control for the automatic benefit of adding a grid). Neither panel alone establishes the claim. The first panel's horizontal spreading only separates coincident marks; it changes no distance. Neutral marks indicate unchanged distance and purple marks indicate improvement. PDF and SVG retain editable text; the 600 dpi PNG is the README preview.

## Sources and statistical meaning

The input directory is `results/q1/acoustic_explanation/dual_grid/`. The plotting script reads `paired_distances.csv`, `permutations.csv`, `summary.json` and `date_blocks.csv`. Their SHA-256 digests are recorded in `q1_dual_grid.provenance.json`; the original tables remain the source data, without redundant copies. All 24 calls and all 3,999 permutations are retained. No classifier is fitted and no measurement is imputed or relabelled.

- Unit: a recorded call, with unknown individual independence; 24 two-voice calls from 9 dates.
- Panel a: raw paired distances in Hz; no error bars or population confidence interval. The connecting line always joins the same call. Equal-distance calls remain at the same height.
- Panel b: distribution of the mean reduction, `mean(d1 - min(d1, d2))`, after permuting F02 among two-voice calls within each date. The 2.5–97.5% range is a permutation reference interval, **not** an uncertainty interval for the observed mean.
- Observed mean reduction: 33.75 Hz. Permutation mean: 24.4854 Hz. Reference interval: 19.0–30.7521 Hz. One statistic is at least as large as observed, so the one-sided conditional p value is `(1 + 1) / (3999 + 1) = 0.0005`. This is one specified exploratory contrast, without a multiple-comparison adjustment.
- The decrease from adding a grid is automatic. The control asks whether the observed pairing is unusually helpful, conditional on within-date exchangeability. Manual measurement coupling and unidentified individual dependence remain possible explanations.
- No photograph, illustrative spectrum, or synthetic observation is used. Style follows the existing repository's sans-serif text and two-voice purple; plot construction is new for this paired/control question.

## Reproduction

From the repository root, using its Python requirements:

```powershell
python -m q1.readme_figures
```

The script validates counts, pairing, source summary statistics, and equal rendered panel geometry before exporting. The optional `--audit-scripts` argument points to a directory containing `audit_panel_alignment.py` for the extended publication QA gate. The checked-in QA reports describe the delivered exports; they do not constitute a test of the acoustic hypothesis.

## Rendered QA

The final exports passed the render-time panel alignment gate (1.5 pt tolerance, equal row edges and widths), the PDF glyph-floor check (minimum 8 pt), and the rendered collision audit (0 failures and 0 warnings). Source preflight passed with one reviewed warning: a PNG preview is supplied instead of TIFF because the delivery target is a GitHub README; vector PDF/SVG are also available. The delivered files and source inputs are hashed in the provenance JSON.

| Panel | Unique evidence | Summary and spread | Unit | Visual inspection |
|---|---|---|---|---|
| a | Locates the observed improvement in individual paired calls; shows the unchanged subset | All raw paired observations; no invented interval | Call, 24 observations from 9 dates | All 24 pairs retained; horizontal spreading is declared. Near-zero observations overlap partially but are not removed. Purple descending lines and grey level lines remain distinct through slope as well as colour. Axis limits include every value. |
| b | Tests whether adding the *observed* second grid is more useful than date-matched random pairing | Histogram of all 3,999 mean reductions; 1 Hz bins. Observed mean is a dashed line; no population CI is implied | Conditional permutation, not an additional biological replicate | Observed line is separated from the main null distribution; its label, panel title, tick labels and footer are clear. Histogram bins span every value. |

Both panels and the assembled export were inspected after the final audit. QA reports are in `qa/q1_dual_grid.*.json`. The mark colours are supplementary: paired slopes and the dashed observed line carry the central comparisons in monochrome as well.

SVG uses LF line endings before hashing, matching the repository attributes. SVG IDs use a fixed salt and PDF/SVG omit creation timestamps. Two consecutive runs in the same environment produced byte-identical PNG, PDF and SVG exports; each SHA-256 matches the recorded provenance.
