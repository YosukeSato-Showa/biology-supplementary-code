#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, sys, json, shutil, zipfile, warnings
import numpy as np
import pandas as pd
from scipy import signal, stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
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
R2_FIG_DIR = os.path.join(R2_DIR, "figures_600dpi")
R2_PKG_DIR = os.path.join(R2_DIR, "Supplementary_Code_S1_biology-4702472")

os.makedirs(R2_FIG_DIR, exist_ok=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1_core_preprocessing_and_gor import (
    TARGET_SFREQ, BIPOLAR_NAMES, FILTERS, load_and_extract_bipolar
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11.5,
    "axes.titlesize": 12.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 9.8,
    "figure.titlesize": 13.5,
})


def save_fig(fig, stem):
    p_png = os.path.join(R2_FIG_DIR, f"{stem}.png")
    fig.savefig(p_png, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [+] Saved 600-DPI PNG: {p_png} ({os.path.getsize(p_png)/1024:.1f} KB)")


def gee_est(df_sub, col_base):
    cols = [f"Pre_{col_base}", f"Peri_{col_base}", f"Post_{col_base}"]
    d = df_sub.dropna(subset=cols).copy()
    lg = pd.melt(d, id_vars=["Subject_ID"], value_vars=cols, var_name="Phase", value_name="Val")
    lg["Phase"] = lg["Phase"].apply(lambda s: s.split("_")[0])
    lg["Val"] = lg["Val"].astype(float)
    m1 = smf.gee("Val ~ C(Phase, Treatment(reference='Pre'))", groups="Subject_ID", data=lg, cov_struct=sm.cov_struct.Exchangeable()).fit()
    m2 = smf.gee("Val ~ C(Phase, Treatment(reference='Peri'))", groups="Subject_ID", data=lg, cov_struct=sm.cov_struct.Exchangeable()).fit()
    m0 = smf.gee("Val ~ 0 + C(Phase)", groups="Subject_ID", data=lg, cov_struct=sm.cov_struct.Exchangeable()).fit()
    ku = "C(Phase, Treatment(reference='Pre'))[T.Peri]"
    kd = "C(Phase, Treatment(reference='Peri'))[T.Post]"
    ciu = m1.conf_int().loc[ku]
    cid = m2.conf_int().loc[kd]
    ci0 = m0.conf_int()
    return {
        "n_subj": int(d["Subject_ID"].nunique()), "n_ev": len(d),
        "pre": float(m0.params["C(Phase)[Pre]"]), "pre_hw": 0.5 * float(ci0.loc["C(Phase)[Pre]", 1] - ci0.loc["C(Phase)[Pre]", 0]),
        "peri": float(m0.params["C(Phase)[Peri]"]), "peri_hw": 0.5 * float(ci0.loc["C(Phase)[Peri]", 1] - ci0.loc["C(Phase)[Peri]", 0]),
        "post": float(m0.params["C(Phase)[Post]"]), "post_hw": 0.5 * float(ci0.loc["C(Phase)[Post]", 1] - ci0.loc["C(Phase)[Post]", 0]),
        "beta": float(m1.params[ku]), "lo": float(ciu[0]), "hi": float(ciu[1]), "p": float(m1.pvalues[ku]),
        "beta_post": float(m2.params[kd]), "lo_post": float(cid[0]), "hi_post": float(cid[1]), "p_post": float(m2.pvalues[kd]),
        "p_peri0": float(m0.pvalues["C(Phase)[Peri]"]),
    }


def compute_ipw_and_stratum_rates(df_val, col_r, meta):
    ep_pos = df_val[df_val["Stratum"] == "Epilepsy_Pos"][col_r].values.astype(int)
    ne_pos = df_val[df_val["Stratum"] == "NonEpilepsy_Referral_Pos"][col_r].values.astype(int)
    ep_neg = df_val[df_val["Stratum"] == "Epilepsy_RandomNeg"][col_r].values.astype(int)
    ne_neg = df_val[df_val["Stratum"] == "NonEpilepsy_Referral_RandomNeg"][col_r].values.astype(int)
    N_ep1 = float(meta["Epilepsy_Detector_Pos_Windows"])
    N_ep0 = float(meta["Epilepsy_Detector_Neg_Windows"])
    N_ne1 = float(meta["Referral_Detector_Pos_Windows"])
    N_ne0 = float(meta["Referral_Detector_Neg_Windows"])
    tp_w = N_ep1 * ep_pos.mean() + N_ne1 * ne_pos.mean()
    fp_w = N_ep1 * (1.0 - ep_pos.mean()) + N_ne1 * (1.0 - ne_pos.mean())
    tn_w = N_ep0 * (1.0 - ep_neg.mean()) + N_ne0 * (1.0 - ne_neg.mean())
    ipw_ppv = 100.0 * tp_w / (N_ep1 + N_ne1)
    ipw_spec = 100.0 * tn_w / (tn_w + fp_w)
    return [
        100.0 * ep_pos.mean(),
        100.0 * ne_pos.mean(),
        100.0 * (1.0 - ne_neg.mean()),
        ipw_ppv,
        ipw_spec,
    ]


def build_clean_flowchart_r2(out_png_path, agree_pct, ikap, r1_ep_ppv, r2_ep_ppv, r1_spec, r2_spec, n_gor_excl, pct_gor_excl, n_awk_ev):
    fig, ax = plt.subplots(figsize=(14.2, 12.0), dpi=600)
    ax.set_xlim(0, 140)
    ax.set_ylim(-1, 118)
    ax.axis("off")

    def draw_card(x, y, w, h, title, body_lines, hdr_color="#2C3E50", body_color="#FFFFFF"):
        hdr_h = 4.3
        outer = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.4",
                                       facecolor=body_color, edgecolor="#1C2833", lw=1.5, zorder=2)
        ax.add_patch(outer)
        hdr = patches.FancyBboxPatch((x, y + h - hdr_h), w, hdr_h, boxstyle="round,pad=0.0,rounding_size=1.4",
                                     facecolor=hdr_color, edgecolor="#1C2833", lw=1.2, zorder=3)
        ax.add_patch(hdr)
        sq = patches.Rectangle((x + 0.15, y + h - hdr_h), w - 0.30, 1.5, facecolor=hdr_color, edgecolor="none", zorder=3)
        ax.add_patch(sq)
        ax.plot([x, x + w], [y + h - hdr_h, y + h - hdr_h], color="#1C2833", lw=1.1, zorder=4)
        ax.text(x + w / 2.0, y + h - hdr_h / 2.0 - 0.1, title, ha="center", va="center",
                fontsize=10.4, fontweight="bold", color="white", zorder=5)
        ax.text(x + w / 2.0, y + (h - hdr_h) / 2.0, "\n".join(body_lines), ha="center", va="center",
                fontsize=9.4, color="#17202A", linespacing=1.40, zorder=5)

    def arrow_down(x, y_top, y_bot):
        ax.annotate("", xy=(x, y_bot), xytext=(x, y_top),
                    arrowprops=dict(arrowstyle="-|>", lw=1.7, color="#1C2833", mutation_scale=15), zorder=4)

    def split_arrow(x_mid, y_top, y_mid, x_left, x_right, y_bot):
        ax.plot([x_mid, x_mid], [y_top, y_mid], color="#1C2833", lw=1.7, zorder=4)
        ax.plot([x_left, x_right], [y_mid, y_mid], color="#1C2833", lw=1.7, zorder=4)
        arrow_down(x_left, y_mid, y_bot)
        arrow_down(x_right, y_mid, y_bot)

    def merge_arrow(x_left, x_right, y_top, y_mid, x_mid, y_bot):
        ax.plot([x_left, x_left], [y_top, y_mid], color="#1C2833", lw=1.7, zorder=4)
        ax.plot([x_right, x_right], [y_top, y_mid], color="#1C2833", lw=1.7, zorder=4)
        ax.plot([x_left, x_right], [y_mid, y_mid], color="#1C2833", lw=1.7, zorder=4)
        arrow_down(x_mid, y_mid, y_bot)

    draw_card(12, 99.0, 116, 17.0,
              "TUH EEG Epilepsy Corpus (v3.0.0) — Complete Unfiltered Cohort",
              [
                  "Total Pool: N = 200 Subjects  |  698 Recording Sessions  |  2,821 EDF Files (631.8 h)",
                  "Epilepsy Cohort: 100 Subjects (530 Sessions, 2,257 EDFs)  |  Non-Epilepsy Referrals: 100 Subjects (168 Sessions, 564 EDFs)",
                  "Official NEDC Clinical Metadata (metadata_v00r.xlsx; 473 Medication Tokens Audited) & .csv_bi Ictal Annotations"
              ], hdr_color="#1B4F72", body_color="#F4F9FD")
    arrow_down(70, 99.0, 94.0)

    draw_card(12, 73.5, 116, 20.5,
              "Standardized Bipolar Preprocessing, Ictal Masking & Dual-Rater Detector Audit",
              [
                  "18-Channel Longitudinal TCP Bipolar Montage, 250 Hz Anti-Aliased Resampling, 60/120 Hz Notch",
                  "Annotated Seizures Masked (±30 s Buffer: 128 Total EDFs [39,361.4 s]; 111 Retained [29,450.7 s])",
                  "Excluded EDFs: n = 205 (180 Duration < 20 s; 14 Missing 10–20 Leads; 11 Purely Ictal)",
                  f"Dual-Rater Blinded Audit (N = 120 Non-Tuning 10-s Pages; Agreement {agree_pct:.1f}%, κ = {ikap:.3f}): Epilepsy PPV {r1_ep_ppv:.0f}–{r2_ep_ppv:.0f}%, IPW Spec {r1_spec:.1f}–{r2_spec:.1f}%"
              ], hdr_color="#2C3E50", body_color="#FBFCFC")
    split_arrow(70, 73.5, 70.5, 37, 103, 67.2)

    draw_card(6, 47.7, 62, 19.5,
              "Retained Epilepsy Interictal Cohort",
              [
                  "100 Subjects  |  528 Sessions  |  2,136 EDFs (514.7 h)",
                  "Active ASM Therapy: 86 / 100 (86.0%)",
                  "4,984 Locked Cortical IEDs in 57 / 100 (1.61% Coverage)",
                  "≥10-s Spike-Free Silence: 100 / 100 (27,704 Blocks)"
              ], hdr_color="#922B21", body_color="#FDEDEC")

    draw_card(72, 47.7, 62, 19.5,
              "Retained Non-Epilepsy Referral Cohort",
              [
                  "100 Subjects  |  168 Sessions  |  480 EDFs (101.3 h)",
                  "Active ASM Therapy: 6 / 100 (6.0%)",
                  "273 Sharp Transients in 32 / 100 (0.45% Coverage)",
                  "≥10-s Spike-Free Silence: 100 / 100 (5,925 Blocks)"
              ], hdr_color="#21618C", body_color="#EBF5FB")
    merge_arrow(37, 103, 47.7, 44.7, 70, 41.5)

    draw_card(12, 25.5, 116, 16.0,
              "Analysis 1: Session-Averaged Static GOR & Multivariable Confounder OLS",
              [
                  "Primary Static Cohort: N = 200 Subjects (100 Epilepsy vs. 100 Non-Epilepsy Referrals; HC3 Robust OLS)",
                  "1:1 Age-Matched Sensitivity Cohort (≤5.0-Year Caliper): N = 174 (87 vs. 87; Welch p = 0.1994)"
              ], hdr_color="#7D6608", body_color="#FEF9E7")
    split_arrow(70, 25.5, 22.5, 37, 103, 19.5)

    draw_card(6, 0.0, 62, 19.5,
              "Analysis 2: Spike-Free & Peri-Spike GOR Audit",
              [
                  "Spike-Free Focal vs. Non-Peak: n = 57 vs. n = 32",
                  "Global Coupling r = 0.892; Perm Null p = 0.267",
                  "2.0-s Peri-IED Variance-Scaling Audit: n = 53 (3,850",
                  f"Triplets; {n_gor_excl} [{pct_gor_excl:.1f}%] GOR ≥ 5 / NaN Removed)"
              ], hdr_color="#1E8449", body_color="#EAFAF1")

    draw_card(72, 0.0, 62, 19.5,
              "Analysis 3: Peri-IED Copula TE & Time-Reversal Audit",
              [
                  f"Subject-Clustered GEE: n = 57 (4,384 IEDs; {n_awk_ev} Awake)",
                  "Non-Shared Pairs, BIC Multi-Lag History (k* = 3, k = 5),",
                  "18-Ch SNR Mixing Sim, Max-Selected Spike-Free Null,",
                  "1:1 Amp+Morphology Match (273 vs. 273) & Time-Reversal"
              ], hdr_color="#5B2C6F", body_color="#F5EEF8")

    fig.savefig(out_png_path, dpi=600, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)
    print(f"  [+] Saved 600-DPI PNG: {out_png_path} ({os.path.getsize(out_png_path)/1024:.1f} KB)")


def main():
    print("=" * 88)
    print("=== BUILDING ROUND 2 600-DPI FIGURES, CANONICAL TABLES & REPOSITORY ZIP ===")
    print("=" * 88)

    df_mf = pd.read_csv(os.path.join(TAB_DIR, "Public_Repository_Full_2821_EDF_Manifest.csv"))
    df_subj = pd.read_csv(os.path.join(TAB_DIR, "Subject_Level_Master_Cohort.csv"))
    df_ols = pd.read_csv(os.path.join(TAB_DIR, "Table2A_Static_OLS_FullModel_With_R2_CI.csv"))
    df_bg = pd.read_csv(os.path.join(TAB_DIR, "SpikeFree_Background_GOR_SubjectLevel.csv"))
    df_bgtab = pd.read_csv(os.path.join(TAB_DIR, "Table2B_SpikeFree_GOR_With_Nulls_and_Sensitivity.csv"))
    df_ev1 = pd.read_csv(os.path.join(TAB_DIR, "Event_Level_PeriIED_and_Controls_Master.csv"))
    sp_path = os.path.join(TAB_DIR, "Reviewer3_Spatial_Gradient_Summary.csv")
    if not os.path.exists(sp_path):
        sp_path = os.path.join(BASE_DIR, "Supplementary_Code_S1_biology-4702472", "manifests_and_tables", "TableS2_Spatial_Distance_Gradient_GEE.csv")
    df_sp1 = pd.read_csv(sp_path)
    df_r2 = pd.read_csv(os.path.join(R2_DIR, "Round2_Master_Event_Audit.csv"))
    df_val_scores = pd.read_csv(os.path.join(R2_VAL_DIR, "Blinded_120Epochs_DualRater_Validation_Scores.csv"))
    with open(os.path.join(R2_VAL_DIR, "Sampling_Frame_Weights_Metadata.json"), "r") as f:
        val_meta = json.load(f)

    sim2_csv = os.path.join(R2_DIR, "Round2_StochasticBurst_18Ch_SNR_Simulation.csv")
    if not os.path.exists(sim2_csv):
        print("[*] Computing 300-trial 18-ch stochastic burst SNR simulation...")
        from run_round2_complete_audit import TCP_BIPOLAR_PAIRS, pos_raw, alias_1020, fast_window_metrics, copula_normalize_np, SOS_4_45, SOS_SPK_12_55
        req_uni = sorted(set([p[0] for p in TCP_BIPOLAR_PAIRS] + [p[1] for p in TCP_BIPOLAR_PAIRS]))
        uni_pos = {u: pos_raw[alias_1020.get(u, u)] for u in req_uni}
        rng_s = np.random.default_rng(20261206)
        t_vec = np.arange(750) / 250.0
        env_burst = 0.25 + 6.5 * np.exp(-0.5 * ((t_vec - 1.50) / 0.065) ** 2)
        s_rows = []
        for tr in range(300):
            src_lead = req_uni[int(rng_s.integers(0, len(req_uni)))]
            src_xyz = uni_pos[src_lead] * 0.85
            s_cort = signal.lfilter([1.0], [1.0, -1.718, 0.81], rng_s.standard_normal(750) * env_burst)
            for scen in ("Instantaneous_SNR_Mixing", "True_Delayed_Propagation_20ms"):
                uni_sig = {}
                for u in req_uni:
                    d_cm = float(np.linalg.norm(uni_pos[u] - src_xyz))
                    att = 1.0 / (1.0 + (d_cm / 3.5) ** 2)
                    sn = signal.lfilter([1.0], [1.0, -0.75], rng_s.standard_normal(750)) * 0.55 + 0.45 * rng_s.standard_normal(750)
                    sig_u = (3.2 * att * s_cort + sn) if scen == "Instantaneous_SNR_Mixing" else (3.2 * att * np.roll(s_cort, 0 if d_cm < 2.5 else min(8, int(round(3 + 0.35 * d_cm)))) + sn)
                    uni_sig[u] = sig_u
                bip_s = np.array([uni_sig[a] - uni_sig[b] for a, b, _ in TCP_BIPOLAR_PAIRS])
                ied_s = signal.sosfiltfilt(SOS_4_45, bip_s, axis=1)
                spk_s = signal.sosfiltfilt(SOS_SPK_12_55, bip_s, axis=1)
                c_mx = int(np.argmax(np.max(np.abs(spk_s[:, 360:391]), axis=1)))
                for ph_nm, (s0, s1) in [("Pre", (63, 188)), ("Peri", (313, 438))]:
                    rw = ied_s[:, s0:s1]; zw = copula_normalize_np(rw)
                    for lg in (1, 3, 5, 8):
                        mm = fast_window_metrics(zw, rw, c_mx, tau=lg, k_fixed=5, k_bic=3)
                        s_rows.append({"Trial": tr, "Scenario": scen, "Phase": ph_nm, "Lag_ms": lg * 4,
                                       "OldNoSh_Eff": mm["OldNoSh_Eff"], "PropK5_Eff": mm["PropK5_Eff"], "PropK5_TR": mm["PropK5_TR"]})
        pd.DataFrame(s_rows).to_csv(sim2_csv, index=False)
    df_sim2 = pd.read_csv(sim2_csv)

    ep_sub = df_subj[df_subj["Group_Binary"] == 1]
    ne_sub = df_subj[df_subj["Group_Binary"] == 0]
    ep_r2 = df_r2[(df_r2["Group"] == "Epilepsy") & (df_r2["Trigger_Type"] == "IED")].copy()
    rnd_r2 = df_r2[(df_r2["Group"] == "Epilepsy") & (df_r2["Trigger_Type"] == "Random_SpikeFree")].copy()

    # FIGURE 1
    fig1, axes1 = plt.subplots(1, 3, figsize=(15.4, 5.2), dpi=600)
    f1_specs = [
        ("Mean_All_GOR_30_80", "A. Unmasked Interictal (30–80 Hz)", 1.10),
        ("Mean_SpkFree_GOR_30_80", "B. Spike-Masked (30–80 Hz)", 1.10),
        ("Mean_SpkFree_GOR_30_55", "C. EMG-Resistant Low-Gamma (30–55 Hz)", 1.60),
    ]
    rng1 = np.random.default_rng(42)
    for ax, (col, ttl, ymax) in zip(axes1, f1_specs):
        v0 = ne_sub[col].dropna().values
        v1 = ep_sub[col].dropna().values
        _, p_mwu = stats.mannwhitneyu(v1, v0, alternative="two-sided")
        all_v = np.concatenate([v0, v1])
        ylo = max(0.0, np.percentile(all_v, 1) - 0.6 * (np.percentile(all_v, 75) - np.percentile(all_v, 25)))
        v0_in = v0[v0 <= ymax]; v1_in = v1[v1 <= ymax]
        n_off = int(np.sum(v0 > ymax) + np.sum(v1 > ymax))
        bp = ax.boxplot([v0_in, v1_in], widths=0.44, patch_artist=True, showfliers=False, medianprops=dict(color="#17202A", lw=2.3))
        bp["boxes"][0].set_facecolor("#AED6F1"); bp["boxes"][1].set_facecolor("#F5B7B1")
        for b in bp["boxes"]:
            b.set_edgecolor("#1C2833"); b.set_linewidth(1.3)
        ax.scatter(rng1.normal(1, 0.06, len(v0_in)), v0_in, color="#1B4F72", alpha=0.55, s=22)
        ax.scatter(rng1.normal(2, 0.06, len(v1_in)), v1_in, color="#922B21", alpha=0.55, s=22)
        ax.set_ylim(ylo, ymax)
        ax.set_xticks([1, 2])
        ax.set_xticklabels([f"Non-Epilepsy\nReferrals (n={len(v0)})", f"Epilepsy\nCohort (n={len(v1)})"], fontweight="bold")
        ax.set_ylabel("Whole-Scalp Mean GOR (2.0-s Windows)")
        sig_s = "*" if p_mwu < 0.05 else " (ns)"
        ax.set_title(f"{ttl}\nMann–Whitney p = {p_mwu:.3f}{sig_s}")
        ax.grid(axis="y", ls=":", alpha=0.55)
        if n_off > 0:
            ax.text(0.97, 0.95, f"▲ Off-scale flatline: n={n_off} (in test)", transform=ax.transAxes,
                    ha="right", va="top", fontsize=9.2, bbox=dict(boxstyle="round,pad=0.25", fc="#FCF3CF", ec="#B7950B"))
    fig1.tight_layout()
    save_fig(fig1, "Figure1_WholeScalp_Static_GOR")

    # FIGURE 2
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(14.6, 5.4), gridspec_kw={"width_ratios": [1.0, 1.45]}, dpi=600)
    s0 = ne_sub["Static_Max_Drive"].dropna().values
    s1 = ep_sub["Static_Max_Drive"].dropna().values
    _, p_st_mwu = stats.mannwhitneyu(s1, s0, alternative="two-sided")
    ymax_s = 0.054
    n_off_s = int(np.sum(s0 > ymax_s) + np.sum(s1 > ymax_s))
    bp2 = ax2a.boxplot([s0[s0 <= ymax_s], s1[s1 <= ymax_s]], widths=0.44, patch_artist=True, showfliers=False, medianprops=dict(color="#17202A", lw=2.3))
    bp2["boxes"][0].set_facecolor("#AED6F1"); bp2["boxes"][1].set_facecolor("#F5B7B1")
    ax2a.scatter(rng1.normal(1, 0.06, np.sum(s0 <= ymax_s)), s0[s0 <= ymax_s], color="#1B4F72", alpha=0.55, s=22)
    ax2a.scatter(rng1.normal(2, 0.06, np.sum(s1 <= ymax_s)), s1[s1 <= ymax_s], color="#922B21", alpha=0.55, s=22)
    ax2a.set_ylim(0.002, 0.055)
    ax2a.set_xticks([1, 2])
    ax2a.set_xticklabels(["Non-Epilepsy\nReferrals (n=100)", "Epilepsy\nCohort (n=100)"], fontweight="bold")
    ax2a.set_ylabel("Session-Averaged Max Net Drive (bits)")
    ax2a.set_title(f"A. Unadjusted Static Max Net Drive\nMann–Whitney p = {p_st_mwu:.2e}*")
    ax2a.grid(axis="y", ls=":", alpha=0.55)
    if n_off_s > 0:
        ax2a.text(0.97, 0.95, f"▲ Off-scale flatline: n={n_off_s} (in test)", transform=ax2a.transAxes,
                  ha="right", va="top", fontsize=9.2, bbox=dict(boxstyle="round,pad=0.25", fc="#FCF3CF", ec="#B7950B"))

    beta_col = "Beta_Coef" if "Beta_Coef" in df_ols.columns else "Beta"
    ols_sub = df_ols[df_ols["Predictor"] != "Intercept"].copy().iloc[::-1].reset_index(drop=True)
    lbl_map = {
        "Group_Binary": "Diagnosis (Epilepsy vs. Referral)",
        "Z_Age": "Age (Standardized Z)",
        "Female": "Sex (Female vs. Male)",
        "Z_Duration": "Recording Duration (Z)",
        "Z_Sessions": "Session Count (Z)",
        "Z_Vigilance": "Occipital α/δ Vigilance (Z)",
        "ASM_Medication": "Active ASM Therapy",
    }
    yp = np.arange(len(ols_sub))
    ax2b.axvline(0.0, color="#17202A", ls="--", lw=1.2)
    for idx_r, (_, r_o) in enumerate(ols_sub.iterrows()):
        b_v = float(r_o[beta_col]); lo_v = float(r_o["CI95_Low"]); hi_v = float(r_o["CI95_High"]); pv = float(r_o["p_value"])
        is_sig = pv < 0.05
        col_c = "#C0392B" if is_sig else "#2C3E50"
        ax2b.errorbar(b_v, idx_r, xerr=[[b_v - lo_v], [hi_v - b_v]], fmt="o", markersize=8.5, color=col_c, lw=2.2, capsize=5)
        star = "*" if is_sig else ""
        ax2b.text(hi_v + 0.00025, idx_r, f"β={b_v:+.4f} (p={pv:.3f}{star})", va="center", fontsize=10.2,
                  color=col_c, fontweight="bold" if is_sig else "normal")
    r2_val = float(df_ols["Model_R2"].iloc[0])
    ax2b.set_yticks(yp)
    ax2b.set_yticklabels([lbl_map.get(k, k) for k in ols_sub["Predictor"]], fontweight="bold")
    ax2b.set_xlim(-0.0032, 0.0098)
    ax2b.set_xlabel("Adjusted OLS Coefficient (bits, ±95% HC3 Robust CI)")
    ax2b.set_title(f"B. Multivariable Confounder Model (N = 200, R² = {r2_val:.3f})")
    ax2b.grid(axis="x", ls=":", alpha=0.55)
    fig2.tight_layout()
    save_fig(fig2, "Figure2_Static_Network_Multivariable_OLS")

    # FIGURE 3
    fig3, (ax3a, ax3b, ax3c) = plt.subplots(1, 3, figsize=(15.8, 5.2), gridspec_kw={"width_ratios": [1.0, 1.05, 1.35]}, dpi=600)
    ep_bg = df_bg[df_bg["Group"] == "Epilepsy"].dropna(subset=["Dom_GOR_30_80", "Other_GOR_30_80"])
    d_oth = ep_bg["Other_GOR_30_80"].values
    d_dom = ep_bg["Dom_GOR_30_80"].values
    for v_o, v_d in zip(d_oth, d_dom):
        ax3a.plot([1, 2], [v_o, v_d], color="#ABB2B9", lw=0.9, alpha=0.65)
    bp3 = ax3a.boxplot([d_oth, d_dom], widths=0.42, patch_artist=True, medianprops=dict(color="#17202A", lw=2.2))
    bp3["boxes"][0].set_facecolor("#D5DBDB"); bp3["boxes"][1].set_facecolor("#F5B7B1")
    ax3a.set_xticks([1, 2])
    ax3a.set_xticklabels(["Non-Peak\nChannels", "IED-Dominant\nChannel"], fontweight="bold")
    ax3a.set_ylabel("Spike-Free GOR (≥10-s Silence, 30–80 Hz)")
    p_raw0 = float(df_bgtab["p_raw"].iloc[0]); p_holm0 = float(df_bgtab["p_Holm_Adjusted"].iloc[0])
    ax3a.set_title(f"A. Paired Epilepsy Background (n={len(ep_bg)})\nPaired p = {p_raw0:.3f}, Holm p = {p_holm0:.2f} (ns)")
    ax3a.grid(axis="y", ls=":", alpha=0.55)

    rp_val, pp_val = stats.pearsonr(d_oth, d_dom)
    ax3b.scatter(d_oth, d_dom, color="#1F618D", alpha=0.75, s=34, edgecolor="white", lw=0.5)
    lims = [0.56, 1.28]
    ax3b.plot(lims, lims, color="#566573", ls="--", lw=1.2, label="Identity (y = x)")
    slp, icp = np.polyfit(d_oth, d_dom, 1)
    xs = np.linspace(0.57, 1.22, 50)
    ax3b.plot(xs, slp * xs + icp, color="#922B21", lw=2.2, label=f"Linear Fit (r = {rp_val:.3f})")
    ax3b.set_xlim(*lims); ax3b.set_ylim(*lims)
    ax3b.set_xlabel("Mean Non-Peak Channels GOR (30–80 Hz)")
    ax3b.set_ylabel("IED-Dominant Channel GOR (30–80 Hz)")
    ax3b.set_title(f"B. Global Inter-Channel Coupling\nPearson r = {rp_val:.3f} (p = {pp_val:.1e})")
    ax3b.legend(loc="upper left")
    ax3b.grid(ls=":", alpha=0.55)

    diff_col = "Mean_Diff" if "Mean_Diff" in df_bgtab.columns else "Diff_Mean"
    bgt_rev = df_bgtab.iloc[::-1].reset_index(drop=True)
    short_lbls = [
        "Referrals Most-Detected (n=32)",
        "Epilepsy Wakefulness Only (n=54)",
        "Epilepsy Non-Temporal Ch (n=54)",
        "Epilepsy Low-Gamma 30–55 Hz (n=56)",
        "Epilepsy Split-Half CV (n=51)",
        "Epilepsy Full 30–80 Hz (n=57)",
    ]
    y3 = np.arange(len(bgt_rev))
    ax3c.axvline(0.0, color="#17202A", ls="--", lw=1.2)
    for idx_b, (_, rb) in enumerate(bgt_rev.iterrows()):
        dv = float(rb[diff_col]); dlo = float(rb["CI95_Low"]); dhi = float(rb["CI95_High"])
        ax3c.errorbar(dv, idx_b, xerr=[[dv - dlo], [dhi - dv]], fmt="s", markersize=7.5, color="#1B4F72", lw=2.1, capsize=4.5)
    perm_p = float(df_bgtab["Permutation_1000_Null_p_Epilepsy"].iloc[0])
    ax3c.set_yticks(y3)
    ax3c.set_yticklabels(short_lbls, fontweight="bold")
    ax3c.set_xlabel("ΔGOR (Dominant minus Non-Peak, ±95% CI)")
    ax3c.set_title(f"C. Circularity & Specificity Controls\nAll Holm p ≥ 0.73; Perm Null p = {perm_p:.3f} (ns)")
    ax3c.grid(axis="x", ls=":", alpha=0.55)
    fig3.tight_layout()
    save_fig(fig3, "Figure3_SpikeFree_GOR_and_Controls")

    # FIGURE 4
    fig4, ((ax4a, ax4b), (ax4c, ax4d)) = plt.subplots(2, 2, figsize=(15.6, 11.4), dpi=600)

    ep_g1 = df_ev1[(df_ev1["Group"] == "Epilepsy") & (df_ev1["Trigger_Type"] == "IED")]
    rnd_g1 = df_ev1[(df_ev1["Group"] == "Epilepsy") & (df_ev1["Trigger_Type"] == "Random_SpikeFree")]
    gcols = ["Pre_GOR_winSD_30_80", "Peri_GOR_winSD_30_80", "Post_GOR_winSD_30_80",
             "Pre_GOR_fixSD_30_80", "Peri_GOR_fixSD_30_80", "Post_GOR_fixSD_30_80"]
    ep_gc_valid = ep_g1.dropna(subset=gcols)
    ep_gc_clean = ep_gc_valid[(ep_gc_valid[gcols] < 5.0).all(axis=1)]
    n_gor_excl = len(ep_g1) - len(ep_gc_clean)
    pct_gor_excl = 100.0 * n_gor_excl / len(ep_g1)
    ep_gc = ep_gc_clean.groupby("Subject_ID")[gcols].mean()

    rg_cols = ["Pre_GOR_fixSD_30_80", "Peri_GOR_fixSD_30_80", "Post_GOR_fixSD_30_80"]
    rnd_gc = rnd_g1.dropna(subset=rg_cols)
    rnd_gc = rnd_gc[(rnd_gc[rg_cols] < 5.0).all(axis=1)].groupby("Subject_ID")[rg_cols].mean()

    dw_mean = float((ep_gc["Peri_GOR_winSD_30_80"] - ep_gc["Pre_GOR_winSD_30_80"]).mean())
    pw_pair = float(stats.ttest_rel(ep_gc["Peri_GOR_winSD_30_80"], ep_gc["Pre_GOR_winSD_30_80"])[1])
    df_mean = float((ep_gc["Peri_GOR_fixSD_30_80"] - ep_gc["Pre_GOR_fixSD_30_80"]).mean())
    pf_pair = float(stats.ttest_rel(ep_gc["Peri_GOR_fixSD_30_80"], ep_gc["Pre_GOR_fixSD_30_80"])[1])
    pr_pair = float(stats.ttest_rel(rnd_gc["Peri_GOR_fixSD_30_80"], rnd_gc["Pre_GOR_fixSD_30_80"])[1])

    xp3 = np.array([0, 1, 2])
    for cols_s, col_c, ls_s, mk_s, lbl_s, df_s in [
        (["Pre_GOR_winSD_30_80", "Peri_GOR_winSD_30_80", "Post_GOR_winSD_30_80"], "#D35400", "--", "s",
         f"Per-Window SD r = 0.2σ_win (Δ={dw_mean:+.3f}, p={pw_pair:.1e} ↑)", ep_gc),
        (["Pre_GOR_fixSD_30_80", "Peri_GOR_fixSD_30_80", "Post_GOR_fixSD_30_80"], "#922B21", "-", "o",
         f"Fixed-Baseline r = 0.2σ_Pre (Δ={df_mean:+.3f}, p={pf_pair:.1e} ↓)", ep_gc),
        (rg_cols, "#566573", ":", "^", f"Spike-Free Triggers Fixed r (p={pr_pair:.3f} ns)", rnd_gc),
    ]:
        means = df_s[cols_s].mean().values
        cis = 1.96 * df_s[cols_s].sem().values
        ax4a.errorbar(xp3, means, yerr=cis, color=col_c, ls=ls_s, marker=mk_s, markersize=8, lw=2.4, capsize=5, label=lbl_s)
    ax4a.set_xticks(xp3)
    ax4a.set_xticklabels(["Pre-IED\n(−3.0 to −1.0 s)", "Peri-IED\n(−1.0 to +1.0 s)", "Post-IED\n(+1.0 to +3.0 s)"], fontweight="bold")
    ax4a.set_ylabel("Subject-Level Local 30–80 Hz GOR (±95% CI)")
    ax4a.set_title(f"A. Local GOR Tolerance Variance-Scaling Inversion (n = {len(ep_gc)})")
    ax4a.legend(loc="upper right", framealpha=0.92)
    ax4a.grid(ls=":", alpha=0.55)

    b_specs = [
        ("1. First-Order y[t−τ]\n(All 17 Ch)", gee_est(ep_r2, "OldAll_Eff"), "#2874A6"),
        ("2. Exclude Shared\nElectrodes", gee_est(ep_r2, "OldNoSh_Eff"), "#1F618D"),
        ("3. Multi-Lag History\n(BIC k*=3, Surr)", gee_est(ep_r2, "PropBIC_Eff"), "#117A65"),
        ("4. Multi-Lag History\n(k=5, Surr)", gee_est(ep_r2, "PropK5_Eff"), "#148F77"),
        ("5. Spike-Free Null\n(Same Max-Amp Rule)", gee_est(rnd_r2, "MaxApex_PropK5_Eff"), "#7F8C8D"),
        ("6. Time-Reversal Test\n(k=5, Fwd − Rev)", gee_est(ep_r2, "PropK5_TR"), "#922B21"),
    ]
    yb = np.arange(len(b_specs))[::-1]
    ax4b.axvline(0.0, color="#17202A", ls="--", lw=1.2)
    for y_i, (lb_b, st_b, col_b) in zip(yb, b_specs):
        bv, lo, hi, pv = st_b["beta"], st_b["lo"], st_b["hi"], st_b["p"]
        ax4b.errorbar(bv, y_i, xerr=[[bv - lo], [hi - bv]], fmt="o", markersize=8.5, color=col_b, lw=2.4, capsize=5)
        sig_tag = f"p={pv:.4f}*" if pv < 0.05 else f"p={pv:.3f} (ns)"
        ax4b.text(max(hi, 0.0) + 0.00022, y_i, f"{bv:+.4f} ({sig_tag})", va="center", fontsize=10.0,
                  color=col_b, fontweight="bold" if pv >= 0.05 or "Time-Reversal" in lb_b else "normal")
    ax4b.set_yticks(yb)
    ax4b.set_yticklabels([x[0] for x in b_specs], fontweight="bold")
    ax4b.set_xlim(-0.0012, 0.0088)
    ax4b.set_xlabel("Peri minus Pre ΔNet Drive (bits, Subject-Clustered 95% CI)")
    ax4b.set_title("B. Stepwise Peri-IED Copula TE Audit (500 ms, 4–45 Hz, 20 ms)")
    ax4b.grid(axis="x", ls=":", alpha=0.55)

    lags_ms = [4, 12, 20, 32]
    piv_s = df_sim2.groupby(["Scenario", "Lag_ms", "Phase"])[["PropK5_Eff", "PropK5_TR"]].agg(["mean", "sem"])
    for scen, mk, col_eff, col_tr, lbl_pref in [
        ("Instantaneous_SNR_Mixing", "s", "#D35400", "#2C3E50", "Instantaneous SNR Mixing"),
        ("True_Delayed_Propagation_20ms", "o", "#117A65", "#922B21", "True ~20-ms Propagation"),
    ]:
        d_eff = [piv_s.loc[(scen, m, "Peri"), ("PropK5_Eff", "mean")] - piv_s.loc[(scen, m, "Pre"), ("PropK5_Eff", "mean")] for m in lags_ms]
        e_eff = [1.96 * np.hypot(piv_s.loc[(scen, m, "Peri"), ("PropK5_Eff", "sem")], piv_s.loc[(scen, m, "Pre"), ("PropK5_Eff", "sem")]) for m in lags_ms]
        d_tr = [piv_s.loc[(scen, m, "Peri"), ("PropK5_TR", "mean")] - piv_s.loc[(scen, m, "Pre"), ("PropK5_TR", "mean")] for m in lags_ms]
        e_tr = [1.96 * np.hypot(piv_s.loc[(scen, m, "Peri"), ("PropK5_TR", "sem")], piv_s.loc[(scen, m, "Pre"), ("PropK5_TR", "sem")]) for m in lags_ms]
        ax4c.errorbar(lags_ms, d_eff, yerr=e_eff, marker=mk, ls="--", lw=2.0, capsize=4, color=col_eff, label=f"{lbl_pref}: Surrogate EffTE")
        ax4c.errorbar(lags_ms, d_tr, yerr=e_tr, marker=mk, ls="-", lw=2.5, capsize=4, color=col_tr, label=f"{lbl_pref}: Time-Reversal")
    ax4c.axhline(0.0, color="#17202A", ls="--", lw=1.1)
    ax4c.set_xticks(lags_ms)
    ax4c.set_xticklabels(["4 ms\n(Lag 1)", "12 ms\n(Lag 3)", "20 ms\n(Lag 5)", "32 ms\n(Lag 8)"], fontweight="bold")
    ax4c.set_ylabel("Simulated Peri minus Pre ΔNet Drive (bits)")
    ax4c.set_title("C. 18-Ch Bipolar SNR-Gradient Simulation (k = 5, Non-Shared)")
    ax4c.legend(loc="upper left", fontsize=9.3, framealpha=0.92)
    ax4c.grid(ls=":", alpha=0.55)

    emp_eff_b, emp_eff_ci, emp_tr_b, emp_tr_ci, p_tr_lags = [], [], [], [], []
    for lg in (1, 3, 5, 8):
        se = gee_est(ep_r2, f"PropK5_Eff_lag{lg}")
        st = gee_est(ep_r2, f"PropK5_TR_lag{lg}")
        emp_eff_b.append(se["beta"]); emp_eff_ci.append(0.5 * (se["hi"] - se["lo"]))
        emp_tr_b.append(st["beta"]); emp_tr_ci.append(0.5 * (st["hi"] - st["lo"]))
        p_tr_lags.append(st["p"])
    p20_eff = gee_est(ep_r2, "PropK5_Eff_lag5")["p"]
    min_ptr = min(p_tr_lags)
    x_lg = np.array(lags_ms, dtype=float)
    ax4d.axhline(0.0, color="#17202A", ls="--", lw=1.1)
    ax4d.errorbar(x_lg - 0.7, emp_eff_b, yerr=emp_eff_ci, marker="o", ls="--", lw=2.2, capsize=5, color="#148F77",
                  label=f"Circular-Surrogate EffTE (k=5; 20 ms p={p20_eff:.3f}*)")
    ax4d.errorbar(x_lg + 0.7, emp_tr_b, yerr=emp_tr_ci, marker="s", ls="-", lw=2.5, capsize=5, color="#922B21",
                  label=f"Time-Reversal Test (k=5; all lags p ≥ {min_ptr:.3f} ns)")
    ax4d.set_xticks(lags_ms)
    ax4d.set_xticklabels(["4 ms\n(Lag 1)", "12 ms\n(Lag 3)", "20 ms\n(Lag 5)", "32 ms\n(Lag 8)"], fontweight="bold")
    ax4d.set_ylabel("Empirical Peri minus Pre ΔNet Drive (bits, ±95% CI)")
    ax4d.set_title("D. Empirical Lag Profile (n = 57; Quad. Trend p ≥ 0.19 ns)")
    ax4d.legend(loc="lower right", fontsize=9.5, framealpha=0.92)
    ax4d.grid(ls=":", alpha=0.55)

    fig4.tight_layout()
    save_fig(fig4, "Figure4_PeriIED_Methodological_Audit")

    yk = df_val_scores["Rater1_Kawauchi_IED"].values.astype(int)
    ys = df_val_scores["Rater2_Sato_IED"].values.astype(int)
    agree_pct = 100.0 * float(np.mean(yk == ys))
    n_v = len(yk)
    po = np.mean(yk == ys)
    pe = (np.mean(yk == 1) * np.mean(ys == 1)) + (np.mean(yk == 0) * np.mean(ys == 0))
    ikap = float((po - pe) / max(1e-12, 1.0 - pe))
    r1_bars = compute_ipw_and_stratum_rates(df_val_scores, "Rater1_Kawauchi_IED", val_meta)
    r2_bars = compute_ipw_and_stratum_rates(df_val_scores, "Rater2_Sato_IED", val_meta)
    n_awk_ev = int(ep_r2["Is_Awake"].sum())

    # SUPPLEMENTARY FIGURE S1
    build_clean_flowchart_r2(
        os.path.join(R2_FIG_DIR, "FigureS1_Participant_and_Audit_Flowchart.png"),
        agree_pct, ikap, r1_bars[0], r2_bars[0], r1_bars[4], r2_bars[4], n_gor_excl, pct_gor_excl, n_awk_ev
    )

    # SUPPLEMENTARY FIGURE S2
    ep_val_pos = df_val_scores[(df_val_scores["Stratum"] == "Epilepsy_Pos") &
                               (df_val_scores["Rater1_Kawauchi_IED"] == 1) &
                               (df_val_scores["Rater2_Sato_IED"] == 1) &
                               (~df_val_scores["Primary_Channel"].str.startswith("FP"))]
    rep_r = ep_val_pos.iloc[0]
    path_map = dict(zip(df_mf["File_ID"], df_mf["EDF_Path"]))
    bip_rep, _, _, _ = load_and_extract_bipolar(path_map[rep_r["File_ID"]])
    sos_clin = signal.butter(3, [0.53, 70.0], btype="bandpass", fs=TARGET_SFREQ, output="sos")
    bip_rep = signal.sosfiltfilt(FILTERS["n60"], bip_rep, axis=1)
    bip_rep = signal.sosfiltfilt(FILTERS["n120"], bip_rep, axis=1)
    bip_rep = signal.sosfiltfilt(sos_clin, bip_rep, axis=1)
    cpt = int(rep_r["Center_Sample_250Hz"])
    s0_t, s1_t = cpt - 1250, cpt + 1250
    t10 = (np.arange(2500) - 1250) / TARGET_SFREQ
    p_idx = BIPOLAR_NAMES.index(rep_r["Primary_Channel"])

    figs2 = plt.figure(figsize=(16.8, 5.8), dpi=600)
    gs2 = gridspec.GridSpec(1, 3, width_ratios=[1.50, 1.15, 0.90], wspace=0.28)

    axs2a = figs2.add_subplot(gs2[0])
    sp = 125.0
    for ci in range(18):
        yo = (17 - ci) * sp
        tr = np.clip(bip_rep[ci, s0_t:s1_t] * 1e6, -165, 165)
        isp = (ci == p_idx)
        axs2a.plot(t10, (-tr) + yo, color="#B03A2E" if isp else "#1C2833", lw=1.25 if isp else 0.72)
    axs2a.axvline(0.0, color="#E74C3C", ls="--", lw=1.4)
    axs2a.set_yticks([(17 - c) * sp for c in range(18)])
    axs2a.set_yticklabels([f"★ {nm}" if i == p_idx else nm for i, nm in enumerate(BIPOLAR_NAMES)], fontsize=8.2, fontweight="bold")
    axs2a.set_xlim(-5.0, 5.0); axs2a.set_ylim(-sp, 18 * sp)
    axs2a.set_xlabel("Time Relative to Cortical IED Peak (s, 10-s Page, Negative Up)")
    axs2a.set_title(f"A. Consensus Cortical IED Epoch ({rep_r['Primary_Channel']})")
    axs2a.grid(axis="x", ls=":", alpha=0.5)

    axs2b = figs2.add_subplot(gs2[1])
    cats = ["Epilepsy\nDet+ PPV", "Referral\nDet+ PPV", "Referral\nRand− NPV", "IPW Corpus\nPPV", "IPW Corpus\nSpecificity"]
    xb = np.arange(len(cats))
    w_b = 0.36
    axs2b.bar(xb - w_b/2, r1_bars, width=w_b, color="#1F618D", edgecolor="#17202A", label="Rater 1 (Independent Epileptologist)")
    axs2b.bar(xb + w_b/2, r2_bars, width=w_b, color="#117A65", edgecolor="#17202A", label="Rater 2 (Blinded Neurosurgeon)")
    for xi, (v1, v2) in enumerate(zip(r1_bars, r2_bars)):
        axs2b.text(xi - w_b/2, v1 + 1.5, f"{v1:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1F618D")
        axs2b.text(xi + w_b/2, v2 + 1.5, f"{v2:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#117A65")
    axs2b.set_ylim(0, 114)
    axs2b.set_xticks(xb)
    axs2b.set_xticklabels(cats, fontsize=9.2, fontweight="bold")
    axs2b.set_ylabel("Percentage (%)")
    axs2b.set_title(f"B. Dual-Rater Blinded Audit (N = {n_v})\nInter-Rater Agreement {agree_pct:.1f}% (κ = {ikap:.3f})")
    axs2b.legend(loc="upper right", fontsize=8.8)
    axs2b.grid(axis="y", ls=":", alpha=0.55)

    axs2c = figs2.add_subplot(gs2[2])
    r_ne = np.log10(ne_sub["IED_Rate_per_hour"].values + 0.1)
    r_ep = np.log10(ep_sub["IED_Rate_per_hour"].values + 0.1)
    _, p_rate = stats.mannwhitneyu(ep_sub["IED_Rate_per_hour"].values, ne_sub["IED_Rate_per_hour"].values, alternative="two-sided")
    bps = axs2c.boxplot([r_ne, r_ep], widths=0.44, patch_artist=True, showfliers=False, medianprops=dict(color="#17202A", lw=2.2))
    bps["boxes"][0].set_facecolor("#AED6F1"); bps["boxes"][1].set_facecolor("#F5B7B1")
    axs2c.scatter(rng1.normal(1, 0.06, len(r_ne)), r_ne, color="#1B4F72", alpha=0.5, s=18)
    axs2c.scatter(rng1.normal(2, 0.06, len(r_ep)), r_ep, color="#922B21", alpha=0.5, s=18)
    trates = [0, 0.5, 2, 10, 50]
    axs2c.set_yticks([np.log10(x + 0.1) for x in trates])
    axs2c.set_yticklabels([f"{x}/h" for x in trates])
    axs2c.set_xticks([1, 2]); axs2c.set_xticklabels(["Referrals\n(n=100)", "Epilepsy\n(n=100)"], fontweight="bold")
    axs2c.set_ylabel("Locked Event Rate (Events/h, Log Scale)")
    axs2c.set_title(f"C. Cohort Event Rates\nMann–Whitney p = {p_rate:.4f}*")
    axs2c.grid(axis="y", ls=":", alpha=0.55)

    figs2.tight_layout()
    save_fig(figs2, "FigureS2_DualRater_Validation_and_Rates")

    # SUPPLEMENTARY FIGURE S3
    figs3, (axs3a, axs3b) = plt.subplots(1, 2, figsize=(14.4, 5.2), dpi=600)
    gw_sub = df_sp1.iloc[3:6]; gf_sub = df_sp1.iloc[6:9]
    tx = np.array([0, 1, 2])
    for sub_g, col_g, ls_g, mk_g, lbl_g in [
        (gw_sub, "#D35400", "--", "s", "Surrounding Non-Peak GOR (Per-Window SD r)"),
        (gf_sub, "#922B21", "-", "o", "Surrounding Non-Peak GOR (Fixed-Baseline r)"),
    ]:
        bv = sub_g["Beta_Peri_Pre"].values
        lo = [bv[i] - float(sub_g["CI95"].iloc[i].strip("[]").split(",")[0]) for i in range(3)]
        hi = [float(sub_g["CI95"].iloc[i].strip("[]").split(",")[1]) - bv[i] for i in range(3)]
        axs3a.errorbar(tx, bv, yerr=[lo, hi], color=col_g, ls=ls_g, marker=mk_g, markersize=8, lw=2.3, capsize=5, label=lbl_g)
    axs3a.axhline(0.0, color="#17202A", ls="--", lw=1.1)
    axs3a.set_xticks(tx)
    axs3a.set_xticklabels(["Proximal\n(≤6.5 cm)", "Intermediate\n(6.5–11.5 cm)", "Distal / Contra.\n(>11.5 cm)"], fontweight="bold")
    axs3a.set_ylabel("Peri minus Pre ΔGOR in Non-Peak Channels (±95% CI)")
    axs3a.set_title("A. Surrounding Non-Peak GOR Scaling Reversal")
    axs3a.legend(loc="upper right")
    axs3a.grid(ls=":", alpha=0.55)

    ep_reg = pd.merge(ep_bg, df_subj[["Subject_ID", "Dominant_Region"]], on="Subject_ID")
    reg_order = ["Frontal_Cortical", "Frontopolar_With_Spread", "Temporal_FrontoTemporal", "CentroParietal", "Posterior_Occipital"]
    reg_short = ["Frontal\nCortical", "Frontopolar\nw/ Spread", "Temporal /\nFronto-Temp", "Centro-\nParietal", "Posterior /\nOccipital"]
    reg_data = [ep_reg[ep_reg["Dominant_Region"] == r]["Dom_GOR_30_80"].values for r in reg_order]
    _, p_anova = stats.f_oneway(*reg_data)
    _, p_kw = stats.kruskal(*reg_data)
    bpr = axs3b.boxplot(reg_data, widths=0.45, patch_artist=True, showfliers=False, medianprops=dict(color="#17202A", lw=2.0))
    for bx in bpr["boxes"]:
        bx.set_facecolor("#D6EAF8")
    for idx_rg, arr_rg in enumerate(reg_data, 1):
        axs3b.scatter(rng1.normal(idx_rg, 0.05, len(arr_rg)), arr_rg, color="#1B4F72", alpha=0.65, s=22)
    axs3b.set_xticks(range(1, 6))
    axs3b.set_xticklabels([f"{nm}\n(n={len(d)})" for nm, d in zip(reg_short, reg_data)], fontsize=9.2, fontweight="bold")
    axs3b.set_ylabel("Spike-Free Focal GOR (30–80 Hz)")
    axs3b.set_title(f"B. Focal GOR Across Anatomical Regions\nANOVA p = {p_anova:.3f}; Kruskal–Wallis p = {p_kw:.3f} (ns)")
    axs3b.grid(axis="y", ls=":", alpha=0.55)

    figs3.tight_layout()
    save_fig(figs3, "FigureS3_Surrounding_GOR_and_Regions")

    # EXPORT UPDATED CANONICAL CSV TABLES & NEDC-COMPLIANT REPOSITORY ZIP
    if os.path.exists(R2_PKG_DIR):
        shutil.rmtree(R2_PKG_DIR)
    code_dst = os.path.join(R2_PKG_DIR, "code")
    man_dst = os.path.join(R2_PKG_DIR, "manifests_and_tables")
    os.makedirs(code_dst, exist_ok=True)
    os.makedirs(man_dst, exist_ok=True)

    orig_pkg = os.path.join(BASE_DIR, "Supplementary_Code_S1_biology-4702472")
    for fn in ("LICENSE", "requirements.txt"):
        shutil.copy2(os.path.join(orig_pkg, fn), os.path.join(R2_PKG_DIR, fn))
    for pyf in sorted(os.listdir(os.path.join(orig_pkg, "code"))):
        if pyf.endswith(".py"):
            shutil.copy2(os.path.join(orig_pkg, "code", pyf), os.path.join(code_dst, pyf))

    shutil.copy2(os.path.join(BASE_DIR, "run_round2_complete_audit.py"), os.path.join(code_dst, "step6_round2_methodological_audit.py"))
    shutil.copy2(os.path.join(BASE_DIR, "print_round2_remaining.py"), os.path.join(code_dst, "step7_round2_matching_and_trends.py"))
    shutil.copy2(os.path.join(BASE_DIR, "build_round2_blinded_120epochs.py"), os.path.join(code_dst, "step8_sample_blinded_120epochs_viewer.py"))
    shutil.copy2(os.path.join(BASE_DIR, "recalc_dual_rater_explicit.py"), os.path.join(code_dst, "step9_evaluate_dual_rater_validation.py"))
    shutil.copy2(os.path.abspath(__file__), os.path.join(code_dst, "step10_render_all_600dpi_figures.py"))

    for csv_f in sorted(os.listdir(os.path.join(orig_pkg, "manifests_and_tables"))):
        if csv_f.endswith(".csv") and csv_f not in ("Table1_PartIII_Blinded_Epileptologist_Validation.csv", "TableS1_PartB_SpikeCoreExcised_and_SurrogateNull.csv"):
            shutil.copy2(os.path.join(orig_pkg, "manifests_and_tables", csv_f), os.path.join(man_dst, csv_f))

    df_f20 = pd.read_csv(os.path.join(TAB_DIR, "Final_Lag20ms_Complete_Sensitivity_Events.csv"))
    ep_f20 = df_f20[(df_f20["Group"] == "Epilepsy") & (df_f20["Trigger_Type"] == "IED")].groupby("Subject_ID")[
        ["Pre_Raw20_4_45", "Pre_Surr20_4_45", "Peri_Raw20_4_45", "Peri_Surr20_4_45", "Post_Raw20_4_45", "Post_Surr20_4_45"]
    ].mean()
    s1b_rows = []
    for base_nm, desc in [("OldAll", "First-Order y[t-tau] Copula TE (All 17 Ch)"),
                          ("OldNoSh", "First-Order y[t-tau] Copula TE (Non-Shared Ch)"),
                          ("PropK5", "Multi-Lag Immediate History k=5 Copula TE (Non-Shared Ch)")]:
        if base_nm == "OldAll":
            p_pre = float(stats.ttest_rel(ep_f20["Pre_Raw20_4_45"], ep_f20["Pre_Surr20_4_45"])[1])
            p_per = float(stats.ttest_rel(ep_f20["Peri_Raw20_4_45"], ep_f20["Peri_Surr20_4_45"])[1])
            p_pst = float(stats.ttest_rel(ep_f20["Post_Raw20_4_45"], ep_f20["Post_Surr20_4_45"])[1])
        else:
            s_rs = ep_r2.groupby("Subject_ID")[[f"Pre_{base_nm}_Raw", f"Pre_{base_nm}_Surr", f"Peri_{base_nm}_Raw", f"Peri_{base_nm}_Surr", f"Post_{base_nm}_Raw", f"Post_{base_nm}_Surr"]].mean()
            p_pre = float(stats.ttest_rel(s_rs[f"Pre_{base_nm}_Raw"], s_rs[f"Pre_{base_nm}_Surr"])[1])
            p_per = float(stats.ttest_rel(s_rs[f"Peri_{base_nm}_Raw"], s_rs[f"Peri_{base_nm}_Surr"])[1])
            p_pst = float(stats.ttest_rel(s_rs[f"Post_{base_nm}_Raw"], s_rs[f"Post_{base_nm}_Surr"])[1])
        lg_exc = pd.DataFrame({
            "Subject_ID": np.concatenate([ep_r2["Subject_ID"].values, ep_r2["Subject_ID"].values]),
            "Is_Exc": np.concatenate([np.zeros(len(ep_r2)), np.ones(len(ep_r2))]),
            "Val": np.concatenate([ep_r2[f"Pre_{base_nm}_Eff"].values, ep_r2[f"SpikeExcised_{base_nm}_Eff"].values]),
        }).dropna()
        g_exc = smf.gee("Val ~ Is_Exc", groups="Subject_ID", data=lg_exc, cov_struct=sm.cov_struct.Exchangeable()).fit()
        s1b_rows.append({
            "Estimator": desc, "Subjects_N": int(ep_r2["Subject_ID"].nunique()),
            "Pre_Raw_vs_Surr_p": p_pre, "Peri_Raw_vs_Surr_p": p_per, "Post_Raw_vs_Surr_p": p_pst,
            "SpikeExcised_EffND_Mean_bits": float(ep_r2[f"SpikeExcised_{base_nm}_Eff"].mean()),
            "SpikeExcised_vs_Pre_GEE_p": float(g_exc.pvalues["Is_Exc"]),
        })
    pd.DataFrame(s1b_rows).to_csv(os.path.join(man_dst, "TableS1_PartB_PrimaryCopulaTE_SpikeExcised_and_SurrogateNull.csv"), index=False)

    df_val_pub = df_val_scores.drop(columns=[c for c in ["EDF_Path"] if c in df_val_scores.columns])
    df_val_pub.to_csv(os.path.join(man_dst, "Blinded_120Epochs_DualRater_Validation_Scores.csv"), index=False)
    shutil.copy2(os.path.join(R2_VAL_DIR, "Round2_DualRater_Validation_Summary_Table.csv"), os.path.join(man_dst, "Table1_PartIII_DualRater_120Epochs_Summary.csv"))
    shutil.copy2(os.path.join(R2_VAL_DIR, "Sampling_Frame_Weights_Metadata.json"), os.path.join(man_dst, "Sampling_Frame_Weights_Metadata.json"))
    shutil.copy2(os.path.join(R2_DIR, "Round2_Core_Estimators_and_MaxAmpControls_GEE.csv"), os.path.join(man_dst, "Table2_PartC_Round2_Audit_Estimators_GEE.csv"))
    shutil.copy2(sim2_csv, os.path.join(man_dst, "Simulation_18Ch_Bipolar_SNR_Mixing_300Trials.csv"))

    mf_pub = pd.read_csv(os.path.join(man_dst, "TUEP_2821_EDF_Analysis_Manifest.csv"))
    if "EDF_Path" in mf_pub.columns:
        mf_pub["Relative_TUEP_Path"] = mf_pub["EDF_Path"].apply(lambda s: s.split("tuh_eeg_epilepsy_v3.0.0/")[-1] if "tuh_eeg_epilepsy_v3.0.0/" in str(s) else os.path.basename(str(s)))
        mf_pub = mf_pub.drop(columns=["EDF_Path"])
        mf_pub.to_csv(os.path.join(man_dst, "TUEP_2821_EDF_Analysis_Manifest.csv"), index=False)

    readme_txt = """# Reproducibility Code, Methodological Audit & Dual-Rater Validation Archive (biology-4702472)

This archive provides the complete end-to-end Python source code, 18-channel TCP bipolar preprocessing,
dual-rater blinded validation sampling and epoch-level scoring tables (N = 120 10-second pages), Sample Entropy /
Gamma Oscillation Regularity (GOR) variance-scaling audit, and Gaussian Copula Transfer Entropy
methodological audit (shared-electrode exclusion, BIC multi-lag target-history conditioning, 18-channel
SNR-asymmetry volume-conduction simulation, 1:1 amplitude/morphology matching, and time-reversal testing).

## NEDC Data Use Compliance
Raw EDF waveforms and clinical text reports from the **TUH EEG Epilepsy Corpus (v3.0.0)** are NOT redistributed
in this repository and must be obtained directly from the Temple University Neural Engineering Data Consortium
(https://isip.piconepress.com/projects/tuh_eeg/) under the standard NEDC Data Usage Agreement. Only de-identified
corpus relative file identifiers and derived summary statistics are included.
"""
    with open(os.path.join(R2_PKG_DIR, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme_txt)

    code_zip = os.path.join(R2_DIR, "Supplementary_Code_S1_biology-4702472.zip")
    with zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(R2_PKG_DIR):
            for fn in sorted(files):
                full_p = os.path.join(root, fn)
                zf.write(full_p, arcname=os.path.relpath(full_p, R2_DIR))
    print(f"[+] Built NEDC-compliant code & data archive: {code_zip} ({os.path.getsize(code_zip)/1024:.1f} KB)")

    fig_zip = os.path.join(R2_DIR, "FIGURES_Round2_600DPI.zip")
    with zipfile.ZipFile(fig_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in sorted(os.listdir(R2_FIG_DIR)):
            if fn.endswith(".png"):
                zf.write(os.path.join(R2_FIG_DIR, fn), arcname=fn)
    print(f"[+] Built 600-DPI figure bundle             : {fig_zip} ({os.path.getsize(fig_zip)/1024/1024:.2f} MB)")


if __name__ == "__main__":
    main()
