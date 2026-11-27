# Figure captions

## Observed pitch and relative peak position

Each point is one of the 108 measured calls (flat 44, modulated 40, two-voice 24), from 16 recording dates. The horizontal axis is F01 and the vertical axis is Fpeak/F01. Colours and symbols identify recorded call types. Dashed integer guides are coordinate references, not fitted decision boundaries. All observations are retained without jitter; coincident points may overlap. This descriptive view separates absolute pitch from relative peak position. It does not establish what cues a penguin hears. Source: `cue_plane.source.csv`.

## Within-two-voice beat consistency

Paired frequency difference and pulse rate are available for 20 of the 24 two-voice recordings, across nine dates. The remaining four lack a pulse-rate observation and are retained in the source table but cannot appear as paired points. The dashed identity line is the ideal two-frequency beat relation, not a fitted biological law. The three largest absolute deviations are labelled with original one-based recording IDs; none is removed or assigned a different harmonic multiple. There is no confidence band because this is a raw-measurement check, not a fitted calibration. Source: `beat_consistency.source.csv`.

## Task A scores from common acoustic measurements

Balanced accuracy is the unweighted mean of the three class recalls, computed from 108 pooled out-of-fold recordings over 16 held-out dates. Models appear in the predeclared comparison order, not score rank. Circles use the largest original probability; triangles divide the same probabilities by training class priors before deciding. Connecting segments show a change of decision rule, not a biological effect. Point estimates have no inferred error bars; the separately saved date-paired comparisons describe conditional uncertainty for fixed predictions. These dates have been used in prior research iterations. Cross-year results remain in the result tables. Source: `common_measurement_scores.source.csv`.

## Task B scores from the recorded-table protocol

The same leave-date-out units and two decision rules are used, but the input can now reveal whether F02 and PulseRate were recorded. Numeric-value models fit imputation values only on training data. The task concerns already measured tables under their recording protocol, not recognition from an unknown waveform. A high score does not establish that the fields can be obtained without prior call-type decisions. No task A/B winner ranking is implied, and no fabricated confidence interval is shown. Source: `recorded_protocol_scores.source.csv`.
