#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, warnings
import numpy as np
import pandas as pd
import mne
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
BASE_DIR = os.environ.get("BIOLOGY_OUT_DIR", "./output")
TAB_DIR = os.path.join(BASE_DIR, "tables")
R2_DIR = os.path.join(BASE_DIR, "round2_audit")

TCP_BIPOLAR_PAIRS = [
    ("FP1", "F7", "FP1-F7"), ("F7", "T3", "F7-T3"), ("T3", "T5", "T3-T5"), ("T5", "O1", "T5-O1"),
    ("FP2", "F8", "FP2-F8"), ("F8", "T4", "F8-T4"), ("T4", "T6", "T4-T6"), ("T6", "O2", "T6-O2"),
    ("FP1", "F3", "FP1-F3"), ("F3", "C3", "F3-C3"), ("C3", "P3", "C3-P3"), ("P3", "O1", "P3-O1"),
    ("FP2", "F4", "FP2-F4"), ("F4", "C4", "F4-C4"), ("C4", "P4", "C4-P4"), ("P4", "O2", "P4-O2"),
    ("FZ", "CZ", "FZ-CZ"),   ("CZ", "PZ", "CZ-PZ"),
]
mont = mne.channels.make_standard_montage("standard_1020")
pos_raw = {k.upper(): v * 100.0 for k, v in mont.get_positions()["ch_pos"].items()}
alias = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
coords = np.array([0.5 * (pos_raw[alias.get(a, a)] + pos_raw[alias.get(b, b)]) for a, b, _ in TCP_BIPOLAR_PAIRS])
dist_cm = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
shared = np.array([[i != j and len({TCP_BIPOLAR_PAIRS[i][0], TCP_BIPOLAR_PAIRS[i][1]} & {TCP_BIPOLAR_PAIRS[j][0], TCP_BIPOLAR_PAIRS[j][1]}) > 0 for j in range(18)] for i in range(18)])

print("=== [CHECK] 18-CH TCP BIPOLAR DISTANCE TIERS vs ELECTRODE SHARING ===")
for nm, msk in [("Proximal (<=6.5 cm)", (dist_cm > 0) & (dist_cm <= 6.5)),
                ("Intermediate (6.5-11.5 cm)", (dist_cm > 6.5) & (dist_cm <= 11.5)),
                ("Distal (>11.5 cm)", dist_cm > 11.5)]:
    print(f"  {nm:28s}: Total={int(msk.sum()):3d} directed pairs | Shared={int((msk & shared).sum()):2d} | Non-Shared={int((msk & ~shared).sum()):3d}")

df_r2 = pd.read_csv(os.path.join(R2_DIR, "Round2_Master_Event_Audit.csv"))
df_diag = pd.read_csv(os.path.join(TAB_DIR, "Diagnostic_Window_Band_Estimator_Comparison.csv"))
df_ev_master = pd.read_csv(os.path.join(TAB_DIR, "Event_Level_PeriIED_and_Controls_Master.csv"))
df_mf = pd.read_csv(os.path.join(TAB_DIR, "Public_Repository_Full_2821_EDF_Manifest.csv"))

ep = df_r2[(df_r2["Group"] == "Epilepsy") & (df_r2["Trigger_Type"] == "IED")].copy()
ne = df_r2[(df_r2["Group"] == "NonEpilepsy_Referral") & (df_r2["Trigger_Type"] == "IED")].copy()

def gee_3phase(df_sub, col_base):
    cols = [f"Pre_{col_base}", f"Peri_{col_base}", f"Post_{col_base}"]
    d = df_sub.dropna(subset=cols).copy()
    if len(d) < 10 or d["Subject_ID"].nunique() < 3:
        return None
    lg = pd.melt(d, id_vars=["Subject_ID"], value_vars=cols, var_name="Phase", value_name="Val")
    lg["Phase"] = lg["Phase"].apply(lambda s: s.split("_")[0])
    m1 = smf.gee("Val ~ C(Phase, Treatment(reference='Pre'))", groups="Subject_ID", data=lg, cov_struct=sm.cov_struct.Exchangeable()).fit()
    m0 = smf.gee("Val ~ 0 + C(Phase)", groups="Subject_ID", data=lg, cov_struct=sm.cov_struct.Exchangeable()).fit()
    ku = "C(Phase, Treatment(reference='Pre'))[T.Peri]"
    ci = m1.conf_int().loc[ku]
    return {
        "Subj_N": int(d["Subject_ID"].nunique()), "Events_N": len(d),
        "Pre": float(m0.params["C(Phase)[Pre]"]), "Peri": float(m0.params["C(Phase)[Peri]"]), "Post": float(m0.params["C(Phase)[Post]"]),
        "Beta": float(m1.params[ku]), "Lo": float(ci[0]), "Hi": float(ci[1]), "p": float(m1.pvalues[ku]),
        "p_Peri0": float(m0.pvalues["C(Phase)[Peri]"]),
    }

print("\n=== [Major 1b & Major 5] Group x Peri Interaction: Unmatched vs 1:1 Amplitude+Morphology Matched ===")
comb_m = pd.concat([ep.assign(Is_Ep=1), ne.assign(Is_Ep=0)], ignore_index=True)
for fc in ("Broadband_PtP_uV", "HalfWidth_ms", "Steepness_uV_ms"):
    v = np.log1p(comb_m[fc].astype(float).values)
    comb_m[f"Z_{fc}"] = (v - np.mean(v)) / (np.std(v) + 1e-12)

ne_m_pool = comb_m[comb_m["Is_Ep"] == 0].copy().reset_index(drop=True)
ep_m_pool = comb_m[comb_m["Is_Ep"] == 1].copy().reset_index(drop=True)
z_cols = ["Z_Broadband_PtP_uV", "Z_HalfWidth_ms", "Z_Steepness_uV_ms"]
ep_z = ep_m_pool[z_cols].to_numpy(dtype=np.float64)
ne_z = ne_m_pool[z_cols].to_numpy(dtype=np.float64)

used_ep = set()
matched_ep_idx, matched_ne_idx = [], []
for idx_n in range(len(ne_z)):
    dz = np.sqrt(np.sum((ep_z - ne_z[idx_n:idx_n+1, :]) ** 2, axis=1))
    for cand in np.argsort(dz):
        c_i = int(cand)
        if c_i not in used_ep and dz[c_i] <= 0.60:
            used_ep.add(c_i)
            matched_ne_idx.append(idx_n)
            matched_ep_idx.append(c_i)
            break

df_matched_pair = pd.concat([ep_m_pool.iloc[matched_ep_idx], ne_m_pool.iloc[matched_ne_idx]], ignore_index=True)
print(f"  1:1 Matched Events: {len(matched_ep_idx)} Epilepsy ({ep_m_pool.iloc[matched_ep_idx]['Subject_ID'].nunique()} subj) vs {len(matched_ne_idx)} Referrals ({ne_m_pool.iloc[matched_ne_idx]['Subject_ID'].nunique()} subj)")
for fc in ("Broadband_PtP_uV", "HalfWidth_ms", "Steepness_uV_ms"):
    v1 = ep_m_pool.iloc[matched_ep_idx][fc].astype(float); v0 = ne_m_pool.iloc[matched_ne_idx][fc].astype(float)
    smd = (v1.mean() - v0.mean()) / np.sqrt(0.5 * (v1.var() + v0.var()) + 1e-12)
    print(f"    Balance {fc:18s}: Ep={v1.mean():.2f}+/-{v1.std():.2f} vs Ref={v0.mean():.2f}+/-{v0.std():.2f} (SMD={smd:+.3f}, MWU p={stats.mannwhitneyu(v1, v0)[1]:.3f})")

for ds_lbl, ds_use in [("Unmatched All Events", comb_m), ("1:1 Amp+Morph Matched", df_matched_pair)]:
    print(f"  --- {ds_lbl} ---")
    for col_i in ("OldAll_Eff", "OldNoSh_Eff", "PropK5_Eff", "PropK5_TR", "PropBIC_Eff", "PropBIC_TR"):
        lg_i = pd.melt(ds_use, id_vars=["Subject_ID", "Is_Ep"], value_vars=[f"Pre_{col_i}", f"Peri_{col_i}"], var_name="Ph", value_name="Val").dropna()
        lg_i["Val"] = lg_i["Val"].astype(float)
        lg_i["Is_Peri"] = (lg_i["Ph"] == f"Peri_{col_i}").astype(int)
        gi = smf.gee("Val ~ Is_Ep * Is_Peri", groups="Subject_ID", data=lg_i, cov_struct=sm.cov_struct.Exchangeable()).fit()
        ci_i = gi.conf_int().loc["Is_Ep:Is_Peri"]
        print(f"    {col_i:14s} | Group x Peri Beta = {gi.params['Is_Ep:Is_Peri']:+.5f} [{ci_i[0]:+.5f}, {ci_i[1]:+.5f}] bits, p = {gi.pvalues['Is_Ep:Is_Peri']:.5f}")

print("\n=== [Major 6, Major 2d & Major 3] Spatial Tiers With vs Without Shared Electrodes + Distance Trend GEE ===")
for mode_lbl, pref in [("All 17 Ch (Old k=1, Incl. Shared)", "TierAll"), ("Non-Shared Only (Old k=1)", "TierNoSh"), ("Proper k=5 Non-Shared Only", "PropTierNoSh")]:
    print(f"  --- {mode_lbl} ---")
    avail_tiers = []
    for t_ord, t_nm in [(0.0, "Prox"), (1.0, "Int"), (2.0, "Dist")]:
        rt = gee_3phase(ep, f"{pref}_{t_nm}")
        if rt is None:
            print(f"    {t_nm:5s} | NO NON-SHARED PAIRS IN THIS TIER!")
        else:
            avail_tiers.append((t_ord, t_nm))
            print(f"    {t_nm:5s} | N_subj={rt['Subj_N']:2d} N_ev={rt['Events_N']:4d} | Pre={rt['Pre']:+.5f}, Peri={rt['Peri']:+.5f}, Post={rt['Post']:+.5f} | Beta(Peri-Pre)={rt['Beta']:+.5f} [{rt['Lo']:+.5f}, {rt['Hi']:+.5f}], p={rt['p']:.4f}")
    d_tr = pd.concat([
        pd.DataFrame({"Subject_ID": ep["Subject_ID"], "Tier_Ord": t_ord, "Surge": ep[f"Peri_{pref}_{t_nm}"] - ep[f"Pre_{pref}_{t_nm}"]})
        for t_ord, t_nm in avail_tiers
    ], ignore_index=True).dropna()
    g_lin = smf.gee("Surge ~ Tier_Ord", groups="Subject_ID", data=d_tr, cov_struct=sm.cov_struct.Exchangeable()).fit()
    print(f"    [Linear Distance Trend Slope]: {g_lin.params['Tier_Ord']:+.5f} bits/tier, p = {g_lin.pvalues['Tier_Ord']:.4f}")

print("\n=== [Major 3] Multiplicity Correction (Holm & BH-FDR) across all 10 Candidate Specifications ===")
ep_d = df_diag[(df_diag["Group"] == "Epilepsy") & (df_diag["Trigger_Type"] == "IED")].copy()
ten_specs = [
    ("1. 2000ms | Hist-4Bin | Gamma 30-80Hz (12ms)", "Hist4Bin_Gam_2000ms"),
    ("2. 2000ms | Copula-TE | Gamma 30-80Hz (12ms)", "Copula_Gam_2000ms_lag3"),
    ("3. 2000ms | Copula-TE | IED 4-45Hz (12ms)",    "Copula_IED4_45_2000ms_lag3"),
    ("4. 500ms  | Copula-TE | Gamma 30-80Hz (4ms)",  "Copula_Gam_500ms_lag1"),
    ("5. 500ms  | Copula-TE | Gamma 30-80Hz (12ms)", "Copula_Gam_500ms_lag3"),
    ("6. 500ms  | Copula-TE | IED 4-45Hz (4ms)",     "Copula_IED4_45_500ms_lag1"),
    ("7. 500ms  | Copula-TE | IED 4-45Hz (12ms)",    "Copula_IED4_45_500ms_lag3"),
    ("8. 500ms  | Copula-TE | IED 4-45Hz (20ms)",    "Copula_IED4_45_500ms_lag5"),
    ("9. 500ms  | Copula-TE | IED 4-45Hz (32ms)",    "Copula_IED4_45_500ms_lag8"),
    ("10. 500ms | Hist-4Bin | IED 4-45Hz (12ms)",    "Hist4Bin_IED4_45_500ms_lag3"),
]
raw_ps, betas_10, labels_10 = [], [], []
for lb, sf in ten_specs:
    lg10 = pd.melt(ep_d, id_vars=["Subject_ID"], value_vars=[f"Pre_{sf}", f"Peri_{sf}"], var_name="P", value_name="V").dropna()
    lg10["Is_Peri"] = (lg10["P"] == f"Peri_{sf}").astype(int)
    g10 = smf.gee("V ~ Is_Peri", groups="Subject_ID", data=lg10, cov_struct=sm.cov_struct.Exchangeable()).fit()
    raw_ps.append(float(g10.pvalues["Is_Peri"]))
    betas_10.append(float(g10.params["Is_Peri"]))
    labels_10.append(lb)
_, p_holm, _, _ = multipletests(raw_ps, method="holm")
_, p_fdr, _, _ = multipletests(raw_ps, method="fdr_bh")
for lb, b_v, rp, hp, fp in zip(labels_10, betas_10, raw_ps, p_holm, p_fdr):
    print(f"  {lb:46s} | Beta={b_v:+.5f} | raw p={rp:.4f} | Holm p={hp:.4f} | FDR q={fp:.4f}")

print("\n=== [Major 3] Multi-Lag Profiles & Polynomial Trend Tests (4, 12, 20, 32 ms) ===")
for m_tag in ("OldNoSh_Eff", "OldNoSh_TR", "PropK5_Eff", "PropK5_TR"):
    print(f"  [{m_tag}]:")
    for lg, ms in [(1, 4), (3, 12), (5, 20), (8, 32)]:
        rl = gee_3phase(ep, f"{m_tag}_lag{lg}")
        print(f"    Lag {ms:2d}ms | Pre={rl['Pre']:+.5f}, Peri={rl['Peri']:+.5f} | Beta(Peri-Pre)={rl['Beta']:+.5f} [{rl['Lo']:+.5f}, {rl['Hi']:+.5f}], p={rl['p']:.4f} (Peri vs 0 p={rl['p_Peri0']:.4f})")
    d_lg = pd.DataFrame({
        "Subject_ID": np.tile(ep["Subject_ID"].values, 4),
        "Lag_ms": np.repeat([4.0, 12.0, 20.0, 32.0], len(ep)),
        "Surge": np.concatenate([ep[f"Peri_{m_tag}_lag{lg}"].values - ep[f"Pre_{m_tag}_lag{lg}"].values for lg in (1, 3, 5, 8)])
    }).dropna()
    d_lg["Lag_c"] = (d_lg["Lag_ms"] - 17.0) / 10.0
    d_lg["Lag_c2"] = d_lg["Lag_c"] ** 2
    gl_m = smf.gee("Surge ~ Lag_c + Lag_c2", groups="Subject_ID", data=d_lg, cov_struct=sm.cov_struct.Exchangeable()).fit()
    print(f"    -> Trend: Linear Beta={gl_m.params['Lag_c']:+.5f} (p={gl_m.pvalues['Lag_c']:.4f}), Quadratic Beta={gl_m.params['Lag_c2']:+.5f} (p={gl_m.pvalues['Lag_c2']:.4f})")

print("\n=== [Minor 3] Exact Window / Event Removal Counts ===")
inc_ep = df_mf[(df_mf["Status"] == "Included") & (df_mf["Group"] == "Epilepsy")]
inc_ne = df_mf[(df_mf["Status"] == "Included") & (df_mf["Group"] == "NonEpilepsy_Referral")]
print(f"  10-s Spike-Free Blocks from Manifest: Epilepsy Total={int(inc_ep['Num_10s_SpikeFree_Blocks'].sum())}, Referrals Total={int(inc_ne['Num_10s_SpikeFree_Blocks'].sum())}")
print(f"  Peri-IED Events (Epilepsy): Total={len(ep)}, Awake(>=0.35)={int(ep['Is_Awake'].sum())}, Removed={len(ep)-int(ep['Is_Awake'].sum())} ({100*(len(ep)-int(ep['Is_Awake'].sum()))/len(ep):.1f}%)")
ep_gor = df_ev_master[(df_ev_master["Group"] == "Epilepsy") & (df_ev_master["Trigger_Type"] == "IED")]
gor_cols = ["Pre_GOR_winSD_30_80", "Peri_GOR_winSD_30_80", "Post_GOR_winSD_30_80", "Pre_GOR_fixSD_30_80", "Peri_GOR_fixSD_30_80", "Post_GOR_fixSD_30_80"]
clean_triplets = ep_gor.dropna(subset=gor_cols)
keep_lt5 = clean_triplets[(clean_triplets[gor_cols] < 5.0).all(axis=1)]
print(f"  Local 2.0-s GOR Triplets (Epilepsy): Total={len(ep_gor)}, Non-NaN={len(clean_triplets)}, Retained(GOR<5)={len(keep_lt5)}, Removed(GOR>=5 or NaN)={len(ep_gor)-len(keep_lt5)} ({100*(len(ep_gor)-len(keep_lt5))/len(ep_gor):.2f}%)")
