#!/usr/bin/env python
from __future__ import annotations

import yaml
import pandas as pd
import numpy as np
import mne
from mne_icalabel.iclabel import iclabel_label_components
from pathlib import Path
import warnings
import matplotlib.pyplot as plt

def compute_channel_qc(raw, ch_names, types_dict):
    """
    Computes robust channel QC criteria for EEG channels and returns bad channels 
    and a DataFrame for channel_qc.csv.
    """
    eeg_channels = [ch for ch in ch_names if types_dict[ch] == 'eeg']
    
    records = []
    
    # Precompute data for EEG channels
    eeg_picks = mne.pick_types(raw.info, eeg=True)
    if len(eeg_picks) == 0:
        return [], pd.DataFrame()
        
    eeg_data = raw.get_data(picks=eeg_picks)
    vars = np.var(eeg_data, axis=1)
    
    # Compute median/MAD for variance (excluding true flats)
    non_flat_vars = vars[vars > 1e-15]
    if len(non_flat_vars) > 0:
        median_var = np.median(non_flat_vars)
        mad_var = np.median(np.abs(non_flat_vars - median_var))
    else:
        median_var, mad_var = 1.0, 1.0
        
    # Precompute correlation (pearsonr)
    # Fast correlation matrix
    df_eeg = pd.DataFrame(eeg_data.T)
    corr_matrix = df_eeg.corr().values
    # For each channel, find 90th percentile correlation with other channels
    max_corrs = np.percentile(np.abs(corr_matrix), 90, axis=1)
    
    # Precompute spectral (Welch PSD ratio)
    sfreq = raw.info['sfreq']
    n_fft = int(sfreq * 2)
    psds, freqs = mne.time_frequency.psd_array_welch(eeg_data, sfreq=sfreq, fmin=1, fmax=45, n_fft=n_fft, verbose=False)
    # Ratio of low freq (1-4 Hz) to high freq (20-45 Hz) as a simple outlier feature
    low_idx = np.where((freqs >= 1) & (freqs <= 4))[0]
    high_idx = np.where((freqs >= 20) & (freqs <= 45))[0]
    
    low_power = np.sum(psds[:, low_idx], axis=1)
    high_power = np.sum(psds[:, high_idx], axis=1)
    # Handle zeros
    high_power[high_power == 0] = 1e-15
    spectral_ratios = low_power / high_power
    
    if len(spectral_ratios) > 0:
        med_spec = np.median(spectral_ratios)
        mad_spec = np.median(np.abs(spectral_ratios - med_spec))
    else:
        med_spec, mad_spec = 1.0, 1.0

    bads = []
    
    for i, ch in enumerate(eeg_channels):
        var_val = vars[i]
        corr_val = max_corrs[i]
        spec_val = spectral_ratios[i]
        
        flat_flag = var_val < 1e-15
        
        # Variance z-score > 5
        var_z = 0
        if mad_var > 0:
            var_z = 0.6745 * (var_val - median_var) / mad_var
        variance_flag = np.abs(var_z) > 5.0
        
        # Spectral z-score > 5
        spec_z = 0
        if mad_spec > 0:
            spec_z = 0.6745 * (spec_val - med_spec) / mad_spec
        spectral_flag = np.abs(spec_z) > 5.0
        
        # Correlation flag < 0.4 max correlation with neighbors
        correlation_flag = corr_val < 0.4
        
        flags = [variance_flag, spectral_flag, correlation_flag]
        n_flags = sum(flags)
        
        final_bad = False
        reason = "good"
        
        if flat_flag:
            final_bad = True
            reason = "flat"
        elif n_flags >= 2:
            final_bad = True
            reason = f"multi_criteria (var={variance_flag}, spec={spectral_flag}, corr={correlation_flag})"
        elif n_flags == 1:
            reason = "suspect_single_criterion"
        
        if final_bad:
            bads.append(ch)
            
        records.append({
            'channel': ch,
            'channel_role': 'scalp_eeg',
            'flat_flag': flat_flag,
            'variance_flag': variance_flag,
            'spectral_flag': spectral_flag,
            'correlation_flag': correlation_flag,
            'final_bad': final_bad,
            'reason': reason
        })
        
    for ch in ch_names:
        if types_dict[ch] == 'misc':
            role = 'external'
            if 'TRIGGER' in ch.upper():
                role = 'trigger'
            elif 'ANNOTATION' in ch.upper():
                role = 'annotation'
                
            records.append({
                'channel': ch,
                'channel_role': role,
                'flat_flag': False,
                'variance_flag': False,
                'spectral_flag': False,
                'correlation_flag': False,
                'final_bad': False,
                'reason': "auxiliary"
            })
        elif types_dict[ch] == 'mastoid':
            records.append({
                'channel': ch,
                'channel_role': 'mastoid',
                'flat_flag': False,
                'variance_flag': False,
                'spectral_flag': False,
                'correlation_flag': False,
                'final_bad': False,
                'reason': "mastoid_reference"
            })
            
    return bads, pd.DataFrame(records)

import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw-dir', default='data/raw_edf')
    parser.add_argument('--interim-dir', default='data/interim')
    parser.add_argument('--manifest', default='data/derived/raw_edf_inventory.csv')
    parser.add_argument('--qc-dir', default='results/qc')
    args = parser.parse_args()

    config_path = Path("config/analysis_config.yaml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    prep_cfg = config['preprocessing']
    
    manifest_path = Path(args.manifest)
    manifest = pd.read_csv(manifest_path)
    
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.interim_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    qc_dir = Path(args.qc_dir)
    qc_dir.mkdir(parents=True, exist_ok=True)
    
    qc_records = []
    ica_records = []
    all_channel_qc = []
    
    for _, row in manifest.iterrows():
        edf_path = raw_dir / "Sinais_NFB" / row['relative_path']
        if not edf_path.exists():
            edf_path = raw_dir / row['relative_path']
        anon_id = row['anon_id']
        timepoint = row['timepoint']
        group = row['group']
        
        print(f"Processing {anon_id} - {timepoint}")
        
        try:
            # 1. Load Raw Data
            raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
            
            # Map standard 10-20 channels
            ch_names = raw.info['ch_names']
            
            rename_dict = {}
            for ch in ch_names:
                new_ch = ch.replace('EEG ', '').replace(' - Pz', '').strip()
                rename_dict[ch] = new_ch
            raw.rename_channels(rename_dict)
            ch_names = raw.info['ch_names']
            
            types_dict = {}
            for ch in ch_names:
                chu = ch.upper()
                if chu in ['A1', 'A2', 'M1', 'M2']:
                    types_dict[ch] = 'mastoid'
                elif any(aux in chu for aux in ['TRIGGER', 'EDF ANNOTATIONS', 'X1', 'X2', 'X3', 'CM']):
                    types_dict[ch] = 'misc'
                else:
                    types_dict[ch] = 'eeg'
            
            # Temporarily treat mastoids as eeg so standard 10-20 montage can map them
            temp_types = {k: ('eeg' if v == 'mastoid' else v) for k, v in types_dict.items()}
            raw.set_channel_types(temp_types, verbose=False)
            
            n_eeg_original = sum(1 for v in types_dict.values() if v == 'eeg')
            n_mastoid = sum(1 for v in types_dict.values() if v == 'mastoid')
            n_auxiliary = sum(1 for v in types_dict.values() if v == 'misc')
            aux_excluded = [k for k, v in types_dict.items() if v == 'misc']
            
            # Identify bad channels robustly
            bads, chan_qc_df = compute_channel_qc(raw, ch_names, types_dict)
            chan_qc_df['subject'] = anon_id
            chan_qc_df['timepoint'] = timepoint
            all_channel_qc.append(chan_qc_df)
            
            raw.info['bads'] = bads
            
            # Set montage
            ten_twenty = mne.channels.make_standard_montage('standard_1020')
            montage_chs = [ch for ch in ch_names if ch in ten_twenty.ch_names]
            if montage_chs:
                raw.set_montage('standard_1020', match_case=False, on_missing='ignore')
            
            # Now set mastoids to misc if they aren't part of the scalp analysis to exclude them from average ref
            # BUT the user said: "A1/A2 or M1/M2 should be preserved as mastoid/reference candidates even if they are not included in the primary scalp analysis."
            # MNE average ref automatically applies to all 'eeg' channels. If we want average ref of SCALP only, mastoids shouldn't be 'eeg' during average ref.
            # We can set mastoids to 'eeg' but exclude them when calling set_eeg_reference, or set them to 'misc' now.
            mastoids = [ch for ch, role in types_dict.items() if role == 'mastoid']
            
            # 2. Amplitude Jump Detection (Abrupt artifacts)
            jump_uv = prep_cfg['artifact_rejection']['jump_detection']['jump_threshold_uv'] * 1e-6
            flat_uv = prep_cfg['artifact_rejection']['segment_rejection']['flat_threshold_uv'] * 1e-6
            
            annotations, jump_bads = mne.preprocessing.annotate_amplitude(
                raw, 
                peak=jump_uv,
                flat=flat_uv,
                bad_percent=5.0,
                min_duration=0.005,
                verbose=False
            )
            raw.set_annotations(raw.annotations + annotations)
            raw.info['bads'] = list(set(raw.info['bads'] + jump_bads))
            
            # 3. ICA Training Copy
            raw_ica = raw.copy()
            # Set mastoids to misc so they don't affect ICA or average ref
            raw_ica.set_channel_types({m: 'misc' for m in mastoids})
            
            # ICA needs average reference according to ICLabel spec
            raw_ica.set_eeg_reference(ref_channels='average', verbose=False)
            raw_ica.filter(l_freq=prep_cfg['ica']['fit_highpass'], 
                           h_freq=prep_cfg['ica']['fit_lowpass'], 
                           verbose=False)
            # Add line noise treatment if necessary (optional notch on ICA copy)
            raw_ica.notch_filter(freqs=[60.0], verbose=False)
            
            # Fit extended Infomax
            ica = mne.preprocessing.ICA(
                method=prep_cfg['ica']['method'], 
                fit_params=prep_cfg['ica']['fit_params'],
                n_components=None, 
                random_state=prep_cfg['ica']['random_state'],
                max_iter=prep_cfg['ica']['max_iter']
            )
            
            # reject_by_annotation=True automatically excludes BAD segments
            ica.fit(raw_ica, reject_by_annotation=True, verbose=False)
            
            # ICLabel classification
            probs_array = iclabel_label_components(raw_ica, ica)
            
            class_names = ["brain", "muscle artifact", "eye blink", "heart beat", "line noise", "channel noise", "other"]
            thresholds = prep_cfg['ica']['rejection']['thresholds']
            
            # Build ica records
            for comp_idx in range(ica.n_components_):
                probs = probs_array[comp_idx]
                prob_dict = {name: probs[i] for i, name in enumerate(class_names)}
                
                winning_class = class_names[np.argmax(probs)]
                max_prob = np.max(probs)
                
                artifact_prob = sum(prob_dict[c] for c in ["muscle artifact", "eye blink", "heart beat", "line noise", "channel noise"])
                brain_prob = prob_dict["brain"]
                
                if artifact_prob >= thresholds['high_confidence_artifact'] and brain_prob <= 0.05:
                    action = "candidate_exclusion"
                elif artifact_prob >= thresholds['intermediate_review']:
                    action = "manual_review_required"
                elif brain_prob >= thresholds['brain_dominant']:
                    action = "retain"
                else:
                    action = "retain_unless_independent_evidence"
                    
                ica_records.append({
                    'subject_id': anon_id,
                    'group': group,
                    'timepoint': timepoint,
                    'component': comp_idx,
                    'brain_probability': prob_dict['brain'],
                    'muscle_probability': prob_dict['muscle artifact'],
                    'eye_probability': prob_dict['eye blink'],
                    'heart_probability': prob_dict['heart beat'],
                    'line_noise_probability': prob_dict['line noise'],
                    'channel_noise_probability': prob_dict['channel noise'],
                    'other_probability': prob_dict['other'],
                    'winning_class': winning_class,
                    'proposed_action': action,
                    'final_action': "",
                    'reason': "",
                    'review_required': "no"  # Frozen automated rule means no manual review
                })
            
            # 4. Analysis Copy
            raw_analysis = raw.copy()
            # Mastoids remain 'eeg' type in raw_analysis for future reference, but are excluded from scalp average ref
            raw_analysis.filter(l_freq=prep_cfg['filtering']['highpass_freq'], 
                                h_freq=prep_cfg['filtering']['lowpass_freq'], 
                                verbose=False)
            
            # Calculate retention
            total_duration = raw_analysis.times[-1]
            bad_annots = [ann['duration'] for ann in raw_analysis.annotations if ann['description'].startswith('BAD')]
            bad_duration = sum(bad_annots)
            usable_duration = total_duration - bad_duration
            
            bad_eeg_channel_names = [b for b in raw.info['bads'] if types_dict.get(b) == 'eeg']
            
            # Append to QC
            qc_records.append({
                'anon_id': anon_id,
                'timepoint': timepoint,
                'n_eeg_channels_original': n_eeg_original,
                'n_mastoid_channels': n_mastoid,
                'n_auxiliary_channels': n_auxiliary,
                'n_bad_eeg_channels': len(bad_eeg_channel_names),
                'n_interpolated_eeg_channels': 0,
                'auxiliary_channels_excluded': "|".join(aux_excluded),
                'bad_eeg_channel_names': "|".join(bad_eeg_channel_names),
                'ica_components': ica.n_components_,
                'ica_n_iter': ica.n_iter_,
                'ica_converged': ica.n_iter_ < ica.max_iter,
                'total_duration': total_duration,
                'jump_artifact_duration': bad_duration,
                'usable_duration': usable_duration,
                'retention_percent': (usable_duration / total_duration) * 100 if total_duration > 0 else 0,
            })
            
            # Save interim data
            base_name = f"{anon_id}_{timepoint}"
            raw_analysis.save(out_dir / f"{base_name}_raw.fif", overwrite=True)
            ica.save(out_dir / f"{base_name}-ica.fif", overwrite=True)
            
        except Exception as e:
            print(f"Error processing {anon_id} {timepoint}: {e}")
            qc_records.append({
                'anon_id': anon_id,
                'timepoint': timepoint,
                'error': str(e)
            })
            
    qc_df = pd.DataFrame(qc_records)
    qc_df.to_csv(qc_dir / "data_retention.csv", index=False)
    
    ica_df = pd.DataFrame(ica_records)
    ica_df.to_csv(qc_dir / "ica_component_classification.csv", index=False)
    
    if all_channel_qc:
        pd.concat(all_channel_qc, ignore_index=True).to_csv(qc_dir / "channel_qc.csv", index=False)
    
    print("Preprocessing completed. QC metrics saved to results/qc/")

if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
