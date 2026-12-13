# Effective reinforcement constraints in multiband sensorimotor rhythm neurofeedback

Version 2.0.0 of the SMR study repository. This retrospective analysis concerns recordings made **during active BrainAvatar neurofeedback**, not the simulator phase-geometry analysis preserved in version 1.0.0.

## Study and principal observations

Eight excavator operators trained over four days, two scheduled 40-minute periods per day (64 periods). The recorded protocol rewarded C3 12-15 Hz enhancement and 4-7 and 20-30 Hz inhibition; its nominal duration requirement was 500 ms. There were 2,551 complete training-minute summaries from 109 eligible acquisitions, 1,017,849 retained 8-Hz amplitude observations (35.34 h) and 120,199 recorded HIT events. Summary coverage was 42.52 h before trimming.

- Mean instantaneous occupancy: theta 85.11%, SMR 78.03%, high beta 96.21%; joint 62.43%.
- Four consecutive sampled observations: joint occupancy 48.85%, product of marginal sustained occupancies 50.49%; difference -1.64 percentage points (95% participant-level CI -2.06 to -1.21; exact sign-flip p=0.0078125).
- Relative allocation of failed four-sample windows: SMR 57.4%, theta 34.5%, high beta 8.1%. Allocation divides each failed window equally among its failed criteria.
- Held-out-participant contemporaneous reward MAE: joint four-sample 4.433 versus instantaneous joint 4.595 and independent four-sample 4.441 events/min. The dependence term adds little prediction accuracy.
- Active-training EEG: 16 first/last afternoon recordings, 629.3 minutes before QC, all 19 scalp sites. Adjusted local C3 SMR-high-beta correlation 0.06925 (n=7); no established C3 specificity.
- Historical September 2017 resting EEG: 46 recordings from 23 coded operators, after excluding known code overlaps with the 2019-2020 study. Local C3 adjusted correlation in eyes-open EEG 0.07670 (n=16; 95% CI 0.01128 to 0.14212; exact p=0.02640; Holm p=0.05280). Sensitivity 1-45 Hz: 0.07769 (n=19; Holm p=0.00960). Common-average and rank-gate replication are unsupported. Participant independence is inferred from recorded codes, not established from the generic EDF identity fields. This is a separate historical acquisition cohort; no external controller or reward log was analyzed.

Four sample timestamps span 375 ms; the four-sample condition is a proxy for a nominal 500-ms window, not an exact replay of the controller. Results characterize observed reinforcement eligibility, not learning impairment, neurofeedback efficacy, or causal neural mechanisms. A permissive criterion may be a guard. The historical recordings required a QC-driven 0.5-45 Hz bandpass (1-45 Hz sensitivity); original unfiltered and high-pass-only analyses were not feasible. The historical test is retrospective. Its two primary endpoints receive Holm correction.

## Reproduce the numerical results

From this directory:

```bash
python -m pip install -r requirements.txt
python -m zipfile -e derived_results.zip .
python reproduce.py
python figures.py
```

`derived_results.zip` contains `data/`, with observed sustained-gate joint-state counts, feedback correlation summaries, participant-level EEG summaries, frozen aggregate statistical tables, spatial weights and historical QC summaries. `gate_counts.csv.gz` contains the eight integer counts for the binary states 000 through 111, in theta/SMR/high-beta order, for each retained minute and k=1,2,4,8. The counts were recovered exactly from observed joint, marginal and exclusive-failure occupancies. No binary time sequence or synthetic EEG was generated. The denominator is 399-k+1 for trimmed modes and 479-k+1 for the untrimmed mode. Release-specific participant identifiers are re-keyed, and minute labels are permuted within periods while preserving the grouping and the correspondence across analysis modes. No dates, individual thresholds, original amplitudes, source filenames or participant crosswalks are distributed. The public script recomputes the exact dependence decomposition, failure allocation, participant/session weighting, held-out regressions, waveform contrasts and historical endpoint statistics. Positive/negative sign counts at numerical zero can differ in secondary historical contrasts after CSV round trips; estimates, confidence intervals, exact probabilities and primary sign counts are verified.

`raw_feedback.py` and `raw_eeg.py` contain the original feature and gate estimators adapted to explicit authorized private manifests. They are not required to reproduce the public statistics. For raw replay, the original private source selection is needed; obtain access from the investigators under the study permissions. The raw-feedback manifest columns are `path,sha256,participant,day,period,session,minute,log_minute,block,theta_median,smr_median,hibeta_median,hit_count`. The original selection inventories 127 acquisitions, splits the four days into periods by the largest start-time gap (at least 120 min), selects the first 40 complete eligible active-training minutes per period, and checks the C3 frequency and 128-sample reward configuration, complete sample summaries, recorded thresholds and HIT counters. The raw-EEG manifest columns are `path,sha256,cohort,participant,condition,start_sample,stop_sample`. For training, use the verified active intervals with 2-s guards and native 256 Hz, condition 1/2 for first/last selected day; for historical recordings, use native 300 Hz, condition OA/OF, first 180 s or available shorter duration. No epoch spans an acquisition boundary. The historical filter is applied to the complete continuous file before cropping. Local rereferencing uses frozen four-nearest-neighbor weights; CAR is a sensitivity. The public raw wrappers require the private selection manifests and have not been used as an independent raw-data reconstruction of the entire archive.

## Ethics and data access

The study was approved by the Ethics Committee of the Federal University of Para (CAAE: 11015918.4.0000.0018) and conducted in accordance with the Declaration of Helsinki. The archive contains only de-identified derived results and code. Original waveforms, controller traces and participant mappings are not redistributed. The manuscript is kept separate from this code release. Version 1.0.0 is preserved for provenance and is not evidence supporting the new results.
