# Q1 research figure contract

Backend: Python with Matplotlib, consistent with the repository workflow. The four figures below are single-panel quantitative plots, not a composed figure plate. All use 180 mm canvas width, vector PDF and SVG with editable text, and a 300 dpi PNG preview. Fonts are at least 8 pt; no target-journal acceptance claim is made.

## Evidence roles

| Figure | Question and claim boundary | Source and unit | Geometry and exclusions |
|---|---|---|---|
| `cue_plane` | Where do the three call types overlap in absolute fundamental frequency and relative peak position? It describes observed cue structure, not a causal acoustic mechanism. | `cues.csv`; all 108 call recordings, 16 recording dates | F01 versus Fpeak/F01; class-specific colour and marker. No rows removed. Integer-ratio guides are coordinate references, not fitted boundaries. Detuning is not a second axis because it is a deterministic function of the ratio. |
| `beat_consistency` | How closely do observed two-voice pulse rates follow the ideal two-frequency beat relation? Agreement or deviation does not independently validate a biological mechanism. | `beat_pairs.csv`; 24 two-voice recordings, of which 20 have paired frequency and pulse measurements over 9 dates | Absolute F02−F01 versus PulseRate, equal axes and an unfitted identity line. Four missing pulse rates cannot be plotted as paired points; they remain in source tables. The three largest absolute discrepancies are labelled by original row ID without deletion, reclassification, or selection of integer multiples. |
| `common_measurement_scores` | How do fixed common-measurement representations and one additive candidate perform under two decision rules? | `scores.csv`; one out-of-fold prediction per recording, 108 recordings and 16 held-out dates | Predeclared model order; ordinary and training-prior-adjusted decisions shown separately. Point estimates only. The additive candidate's tuning stays inside each outer training split. |
| `recorded_protocol_scores` | How much label-prediction information is present in the recorded table's observation flags and numeric values? | Same leave-date-out units, task B only | Separate plot and caption from task A. A high score is not evidence of recognition from unknown raw audio. Numerical missing-value encoding is learned only from training data. |

## Statistics and uncertainty

The two score plots show balanced accuracy, the mean of the three class recalls. They do not display invented confidence intervals. The saved paired date-resampling comparisons quantify conditional uncertainty for fixed out-of-fold predictions; reused dates and overlapping training sets do not constitute independent replication. Performance is not sorted into a winner leaderboard, and task A/B scores are not pooled into one scientific claim. Cross-year stress tests remain in result tables and the research report rather than adding another figure family.

## Export and QA

Each figure exports PDF, SVG, PNG and a source-data CSV. A render-time single-axis geometry record states that multi-panel alignment is not applicable. Run the skill's source, PDF glyph-size and collision audits on the final render; these checks supplement visual inspection. An intentional raw-point overlap is allowed, but labels must remain clear. Counts and the absence of plotted uncertainty are explicit in `figures/captions.md`. `figures/manifest.json` records input hashes and output filenames. All drawing is deterministic and uses real saved results; no simulated points or jitter are added.
