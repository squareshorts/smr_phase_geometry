#!/usr/bin/env python
"""Validate the public derived results for the phase-geometry manuscript."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "derived"

required = [
    "benchmark_inventory_public.csv",
    "benchmark_phase_geometry_trajectories_public.csv",
    "benchmark_phase_geometry_inference.csv",
    "benchmark_rest_transfer_public.csv",
    "primary_SMR_C3_results_public.csv",
    "pac_results_public.csv",
    "k_sensitivity_primary_public.csv",
]

for name in required:
    path = DATA / name
    if not path.exists():
        raise FileNotFoundError(path)

inventory = pd.read_csv(DATA / "benchmark_inventory_public.csv")
traj = pd.read_csv(DATA / "benchmark_phase_geometry_trajectories_public.csv")
inf = pd.read_csv(DATA / "benchmark_phase_geometry_inference.csv")
transfer = pd.read_csv(DATA / "benchmark_rest_transfer_public.csv")
smr = pd.read_csv(DATA / "primary_SMR_C3_results_public.csv")
pac = pd.read_csv(DATA / "pac_results_public.csv")
ksens = pd.read_csv(DATA / "k_sensitivity_primary_public.csv")

# Cohort/QC structure.
assert len(inventory) == 13

eligible = (
    inventory["primary_15min_eligible"]
    .astype(str)
    .str.lower()
    .eq("true")
    .sum()
)
assert eligible == 12

primary_traj = traj[
    traj["analysis_set"].eq("primary_first_15_min")
].copy()

assert primary_traj["subject"].nunique() == 12
assert len(primary_traj) == 60
assert primary_traj["gini_phase_sensitivity"].notna().sum() == 59

# Participant-level primary result.
primary_rows = inf[
    inf["analysis_set"].eq("primary_first_15_min")
    & inf["metric"].eq("gini_phase_sensitivity")
].copy()

effect = pd.to_numeric(primary_rows["effect_estimate"], errors="coerce")

main = primary_rows[
    np.isclose(
        effect,
        -0.00262553254234,
        rtol=0.0,
        atol=1e-9,
    )
]

assert len(main) == 1
main = main.iloc[0]

assert np.isclose(
    float(main["trained_mean_slope"]),
    -0.0010730484432,
    rtol=0.0,
    atol=1e-9,
)
assert np.isclose(
    float(main["control_mean_slope"]),
    0.0015524840991435,
    rtol=0.0,
    atol=1e-9,
)
assert np.isclose(
    float(main["ci_lower_95"]),
    -0.00487053664386,
    rtol=0.0,
    atol=1e-9,
)
assert np.isclose(
    float(main["ci_upper_95"]),
    -0.000397307877815,
    rtol=0.0,
    atol=1e-9,
)
assert np.isclose(
    float(main["standardized_effect_estimate"]),
    -1.16757297565,
    rtol=0.0,
    atol=1e-9,
)
assert np.isclose(
    float(main["p_exact_two_sided"]),
    0.0707070707071,
    rtol=0.0,
    atol=1e-9,
)

# Window-level fixed-effects sensitivity.
window = inf[
    inf["analysis_set"].eq("primary_first_15_min_window_fixed_effect")
    & inf["metric"].eq("gini_phase_sensitivity")
].copy()

assert len(window) == 1
window = window.iloc[0]

assert np.isclose(
    float(window["effect_estimate"]),
    -0.00264559655652,
    rtol=0.0,
    atol=1e-9,
)

assert np.isclose(
    float(window["p_exact_two_sided"]),
    0.0828282828283,
    rtol=0.0,
    atol=1e-9,
)

# Neighborhood-size sensitivity.
assert ksens["k"].astype(int).tolist() == [5, 10, 20, 30]
assert (
    pd.to_numeric(
        ksens["trained_minus_control_per_min"],
        errors="raise",
    ) < 0
).all()

k10 = ksens[ksens["k"].eq(10)].iloc[0]

assert np.isclose(
    float(k10["trained_minus_control_per_min"]),
    -0.00262553254234,
    rtol=0.0,
    atol=1e-9,
)
assert np.isclose(
    float(k10["exact_permutation_p"]),
    0.0707070707071,
    rtol=0.0,
    atol=1e-9,
)

# Structural checks for resting-state transfer inputs.
assert len(smr) == 16
assert len(pac) == 16
assert len(transfer) == 20

print("PUBLIC RESULT VALIDATION PASSED")
print("13 benchmark recordings; 12 primary participants")
print("60 primary windows; 59 valid Gini observations")
print(
    "Primary trained-control slope difference: "
    f"{float(main['effect_estimate']):.6f}/min"
)
print(
    "95% bootstrap CI: "
    f"[{float(main['ci_lower_95']):.6f}, "
    f"{float(main['ci_upper_95']):.6f}]"
)
print(
    "Hedges g: "
    f"{float(main['standardized_effect_estimate']):.2f}"
)
print(
    "Exact participant-label p: "
    f"{float(main['p_exact_two_sided']):.4f}"
)
print(
    "Window-level coefficient: "
    f"{float(window['effect_estimate']):.6f}/min; "
    f"p={float(window['p_exact_two_sided']):.4f}"
)
print("k-sensitivity direction preserved for k = 5, 10, 20, 30")


