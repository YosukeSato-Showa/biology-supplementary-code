#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step11_three_scenario_simulation_and_figures.py
Reproduces the three-scenario 18-channel longitudinal TCP bipolar simulation
(N = 300 trials per scenario: Pure Instantaneous SNR Mixing, Combined Instantaneous
Lead-Field Mixing + True 20-ms Cortical Propagation, and Pure ~20-ms Delayed
Propagation) and renders the updated 600-DPI Figure 4, Figure S1, and Figure S2
with independent Rater 1 as the primary validation reference.
"""
import os, sys, json, shutil, zipfile, warnings
import numpy as np
import pandas as pd
from scipy import signal, stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
import mne
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

BASE_DIR = os.environ.get("BIOLOGY_OUT_DIR", "./output")
TAB_DIR = os.path.join(BASE_DIR, "tables")
R2_DIR = os.path.join(BASE_DIR, "round2_audit")
R2_VAL_DIR = os.path.join(R2_DIR, "blinded_validation_120")
R3_DIR = os.path.join(BASE_DIR, "round3_minor_rev")
R3_FIG_DIR = os.path.join(R3_DIR, "figures_600dpi")

os.makedirs(R3_FIG_DIR, exist_ok=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from step1_core_preprocessing_and_gor import (
    TARGET_SFREQ, TCP_BIPOLAR_PAIRS, BIPOLAR_NAMES, FILTERS, load_and_extract_bipolar
)
from step6_round2_methodological_audit import (
    pos_raw, alias_1020, fast_window_metrics, copula_normalize_np, SOS_4_45, SOS_SPK_12_55
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11.5,
    "axes.titlesize": 12.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 9.3,
    "figure.titlesize": 13.5,
})


def run_3scenario_18ch_simulation(n_trials=300):
    req_uni = sorted(set([p[0] for p in TCP_BIPOLAR_PAIRS] + [p[1] for p in TCP_BIPOLAR_PAIRS]))
    uni_pos = {u: pos_raw[alias_1020.get(u, u)] for u in req_uni}
    rng_s = np.random.default_rng(20261206)
    t_vec = np.arange(750) / 250.0
    env_burst = 0.25 + 6.5 * np.exp(-0.5 * ((t_vec - 1.50) / 0.065) ** 2)
    env_sec = 0.25 + 2.5 * np.exp(-0.5 * ((t_vec - 1.52) / 0.065) ** 2)

    s_rows = []
    for tr in range(n_trials):
        src_lead = req_uni[int(rng_s.integers(0, len(req_uni)))]
        src_xyz = uni_pos[src_lead] * 0.85

        cands2 = [u for u in req_uni if 6.0 <= np.linalg.norm(uni_pos[u] - uni_pos[src_lead]) <= 11.5]
        if not cands2:
            cands2 = [u for u in req_uni if u != src_lead]
        sec_lead = cands2[int(rng_s.integers(0, len(cands2)))]
        sec_xyz = uni_pos[sec_lead] * 0.85

        s_cort = signal.lfilter([1.0], [1.0, -1.718, 0.81], rng_s.standard_normal(750) * env_burst)
        xi_sec = signal.lfilter([1.0], [1.0, -1.718, 0.81], rng_s.standard_normal(750) * env_sec)
        s_sec_prop = 0.75 * np.roll(s_cort, 5) + 0.45 * xi_sec

        for scen in ("Instantaneous_SNR_Mixing", "Combined_Instantaneous_and_Delayed_20ms", "True_Delayed_Propagation_20ms"):
            uni_sig = {}
            for u in req_uni:
                d1 = float(np.linalg.norm(uni_pos[u] - src_xyz))
                a1 = 1.0 / (1.0 + (d1 / 3.5) ** 2)
                sn = signal.lfilter([1.0], [1.0, -0.75], rng_s.standard_normal(750)) * 0.55 + 0.45 * rng_s.standard_normal(750)
                if scen == "Instantaneous_SNR_Mixing":
                    sig_u = 3.2 * a1 * s_cort + sn
                elif scen == "Combined_Instantaneous_and_Delayed_20ms":
                    d2 = float(np.linalg.norm(uni_pos[u] - sec_xyz))
                    a2 = 1.0 / (1.0 + (d2 / 3.5) ** 2)
                    sig_u = 3.2 * a1 * s_cort + 2.4 * a2 * s_sec_prop + sn
                else:
                    d_pts = 0 if d1 < 2.5 else min(8, int(round(3 + 0.35 * d1)))
                    sig_u = 3.2 * a1 * np.roll(s_cort, d_pts) + sn
                uni_sig[u] = sig_u

            bip_s = np.array([uni_sig[a] - uni_sig[b] for a, b, _ in TCP_BIPOLAR_PAIRS])
            ied_s = signal.sosfiltfilt(SOS_4_45, bip_s, axis=1)
            spk_s = signal.sosfiltfilt(SOS_SPK_12_55, bip_s, axis=1)
            c_mx = int(np.argmax(np.max(np.abs(spk_s[:, 360:391]), axis=1)))

            for ph_nm, (s0, s1) in [("Pre", (63, 188)), ("Peri", (313, 438))]:
                rw = ied_s[:, s0:s1]
                zw = copula_normalize_np(rw)
                for lg in (1, 3, 5, 8):
                    mm = fast_window_metrics(zw, rw, c_mx, tau=lg, k_fixed=5, k_bic=3)
                    s_rows.append({
                        "Trial": tr, "Scenario": scen, "Phase": ph_nm, "Lag_ms": lg * 4,
                        "OldNoSh_Eff": mm["OldNoSh_Eff"],
                        "PropK5_Eff": mm["PropK5_Eff"],
                        "PropK5_TR": mm["PropK5_TR"],
                        "SNR_Ratio_dB": mm["SNR_Ratio_dB"],
                    })
    return pd.DataFrame(s_rows)


if __name__ == "__main__":
    df_sim = run_3scenario_18ch_simulation(n_trials=300)
    out_csv = os.path.join(R3_DIR, "Simulation_18Ch_Bipolar_3Scenarios_300Trials.csv")
    df_sim.to_csv(out_csv, index=False)
    print(f"[+] Saved {out_csv} ({len(df_sim)} rows)")
