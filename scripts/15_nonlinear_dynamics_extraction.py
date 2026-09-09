#!/usr/bin/env python
from __future__ import annotations

import pandas as pd
import numpy as np
import mne
import yaml
from pathlib import Path
from scipy.spatial.distance import pdist, squareform
from scipy.linalg import svd, eig
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler
import warnings

warnings.filterwarnings('ignore')

def hankel_matrix(x, d):
    N = len(x)
    return np.array([x[i:N-d+i+1] for i in range(d)])

def hankel_dmd(x, d, r=None):
    H = hankel_matrix(x, d)
    X = H[:, :-1]
    Y = H[:, 1:]
    
    U, s, Vh = svd(X, full_matrices=False)
    if r is not None:
        U, s, Vh = U[:, :r], s[:r], Vh[:r, :]
        
    Atilde = U.T.conj() @ Y @ Vh.T.conj() @ np.diag(1/s)
    evals, evecs_right = eig(Atilde)
    _, evecs_left_tilde = eig(Atilde.T.conj())
    
    L = evecs_left_tilde
    R = evecs_right
    diag = np.diag(L.T.conj() @ R)
    L = L / diag.conj()
    
    V_L = U @ L
    Psi = V_L.T.conj() @ X
    
    return evals, Psi, X.T

def phase_gradient(X, phase, k=10):
    nn = NearestNeighbors(n_neighbors=k+1).fit(X)
    distances, indices = nn.kneighbors(X)
    
    grad_mag = []
    Z = np.exp(1j * phase)
    
    for i in range(len(X)):
        idx = indices[i, 1:]
        dx = X[idx] - X[i]
        dz = Z[idx] - Z[i]
        g, _, _, _ = np.linalg.lstsq(dx, dz, rcond=None)
        grad_mag.append(np.linalg.norm(g))
        
    return np.array(grad_mag)

def gini(array):
    array = np.array(array, dtype=np.float64)
    array = array[~np.isnan(array)]
    if len(array) == 0: return np.nan
    array = np.sort(array)
    index = np.arange(1, array.shape[0]+1)
    n = array.shape[0]
    return ((np.sum((2 * index - n  - 1) * array)) / (n * np.sum(array)))


def process_epoch(c3, dt=1/300, tau=10, m=5):
    c3 = RobustScaler().fit_transform(c3.reshape(-1, 1)).flatten()
    
    evals, Psi, X = hankel_dmd(c3, d=m*tau, r=10)
    
    freqs = np.imag(np.log(evals)) / (2*np.pi*dt)
    sigmas = np.real(np.log(evals)) / dt
    
    # STRICT 12-15 Hz SMR definition for Koopman mode
    valid_modes = np.where((np.abs(freqs) >= 12) & (np.abs(freqs) <= 15))[0]
    if len(valid_modes) == 0:
        return None
        
    mode_energies = [np.mean(np.abs(Psi[i])) for i in valid_modes]
    idx = valid_modes[np.argmax(mode_energies)]
    
    phase = np.unwrap(np.angle(Psi[idx]))
    f_smr = np.abs(freqs[idx])
    sigma_smr = sigmas[idx]
    
    # 1. DMD Modal Decay (-Re(lambda)*T)
    dmd_modal_decay = -sigma_smr / f_smr
    
    # 2. Phase-Gradient Gini (k=10 validated)
    grad_mag = phase_gradient(X, phase, k=10)
    gini_pg = gini(grad_mag)
    
    # 3. Phase Coherence Radius (test thresholds: 90th, 95th, 99th percentile)
    X_mean = np.mean(X, axis=0)
    dists = np.linalg.norm(X - X_mean, axis=1)
    D_manifold = np.max(dists)
    
    # We define the core limit cycle density.
    # The gradient threshold is based on the median gradient.
    median_grad = np.median(grad_mag)
    
    rc_norms = {}
    for pct in [90, 95, 99]:
        multiplier = {90: 2.0, 95: 3.0, 99: 5.0}[pct]
        grad_thresh = multiplier * median_grad
        bad_points = dists[grad_mag > grad_thresh]
        if len(bad_points) > 0:
            r_c = np.min(bad_points)
        else:
            r_c = D_manifold
            
        rc_norms[f'rc_norm_{pct}'] = r_c / D_manifold if D_manifold > 0 else 0
    
    res = {
        'gini_pg': gini_pg,
        'dmd_modal_decay': dmd_modal_decay,
    }
    res.update(rc_norms)
    return res

def main():
    interim_dir = Path("data/interim")
    manifest = pd.read_csv("data/derived/raw_edf_inventory.csv")
    
    # Load global embedding parameters
    try:
        with open("results/global_embedding_params.yaml", "r") as f:
            params = yaml.safe_load(f)
            global_tau = params['tau']
            global_m = params['m']
    except:
        global_tau = 10
        global_m = 5

    results = []
    
    for _, row in manifest.iterrows():
        anon_id = row['anon_id']
        timepoint = row['timepoint']
        group = row['group']
        base_name = f"{anon_id}_{timepoint}"
        clean_path = interim_dir / f"{base_name}_clean_raw.fif"
        
        if not clean_path.exists():
            continue
            
        print(f"Processing {base_name}...")
        raw = mne.io.read_raw_fif(clean_path, preload=True, verbose=False)
        dt = 1.0 / raw.info['sfreq']
        
        r_crop = raw.copy().crop(tmin=10.0, tmax=raw.times[-1] - 10.0)
        epochs = mne.make_fixed_length_epochs(r_crop, duration=2.0, overlap=1.0, preload=True, verbose=False)
        epochs.drop_bad(reject=dict(eeg=150e-6), flat=dict(eeg=1e-8), verbose=False)
        
        if len(epochs) == 0:
            continue
            
        try:
            c3_idx = epochs.info.ch_names.index('C3')
        except ValueError:
            continue
            
        data = epochs.get_data(copy=False)
        
        subj_res = []
        for i in range(len(epochs)):
            res = process_epoch(data[i, c3_idx, :], dt=dt, tau=global_tau, m=global_m)
            if res is not None:
                subj_res.append(res)
                
        if len(subj_res) > 0:
            df_subj = pd.DataFrame(subj_res)
            avg_res = df_subj.mean(axis=0).to_dict()
            avg_res['anon_id'] = anon_id
            avg_res['timepoint'] = timepoint
            avg_res['group'] = group
            results.append(avg_res)
            
    if results:
        df_final = pd.DataFrame(results)
        df_final.to_csv("results/tables/phase_geometry_features_corrected.csv", index=False)
        print(f"Saved corrected phase-geometry features for {len(df_final)} recordings.")

if __name__ == '__main__':
    main()
