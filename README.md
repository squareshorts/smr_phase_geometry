# SMR neurofeedback research

## Version 2.0.0 — Effective reinforcement constraints in multiband sensorimotor rhythm neurofeedback

The current study examines actual active-training EEG and BrainAvatar feedback records across 64 scheduled training periods. See [`reinforcement_constraints/README.md`](reinforcement_constraints/README.md) for results, data access, and executable reproduction instructions. The new historical resting-EEG comparison offers partial physiological corroboration, not external controller validation.

The original phase-geometry materials remain below for historical provenance and are not evidence supporting the new study. The published v1.0.0 release is unchanged. The earlier trained and control benchmark recordings were collected at different assessment stages; their contrast should not be interpreted as a matched treatment effect.

---

# Time-resolved phase geometry of sensorimotor EEG

Reproducibility materials for the manuscript:

**Time-resolved phase geometry of sensorimotor EEG in neurofeedback-trained and control operators**

Target journal: *Cognitive Neurodynamics*.

## Public contents

- `data/derived/`: de-identified numerical outputs used for the reported analyses.
- `scripts/02_preprocess_eeg.py`: validated EEG preprocessing implementation.
- `scripts/15_nonlinear_dynamics_extraction.py`: validated Hankel-DMD and empirical phase-geometry implementation.
- `scripts/validate_public_results.py`: independent validation of the principal numerical results from the public derived tables.
- `config/`: distributable frozen analysis settings.

## Primary result

During the first 15 minutes of the benchmark recording, the trained-minus-control difference in the temporal slope of the Gini coefficient of empirical phase sensitivity was -0.002626/min.

The participant-level estimate had a 95% stratified participant-bootstrap interval of [-0.004871, -0.000397], Hedges g = -1.17, and an exact two-sided participant-label permutation p = 0.0707.

A window-level fixed-effects sensitivity analysis gave a trained-minus-control interaction coefficient of -0.002646/min with exact participant-label p = 0.0828.

Repeating the first-15-minute analysis with neighborhood sizes k = 5, 10, 20, and 30 preserved a negative trained-minus-control contrast at every tested scale, although the magnitude of the contrast and inferential strength varied.

## Validate the public results

Install the dependencies listed in `requirements.txt`, then run:

    python scripts/validate_public_results.py

A successful run reports `PUBLIC RESULT VALIDATION PASSED` and verifies the primary participant-level result, the window-level sensitivity result, and the neighborhood-size sensitivity analysis.

## Data access and privacy

The original EEG recordings are not distributed publicly because they are subject to the ethical and institutional restrictions governing the source study and contain participant-level acquisition information.

Private participant crosswalks, original benchmark identifiers, filenames, acquisition dates, and other identifying provenance fields are excluded from this repository.

The public archive contains de-identified derived numerical tables sufficient to inspect and independently verify the statistical results reported in the manuscript.

The private raw-data orchestration script is not distributed because it contains participant-crosswalk and original-recording logic. The validated preprocessing and phase-geometry implementations themselves are included.

## Citation

Please cite the associated manuscript and the archived Zenodo release. The Zenodo DOI will be added after the first public release is minted.
