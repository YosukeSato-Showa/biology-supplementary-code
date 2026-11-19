#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import mne
from scipy import signal, stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from numba import njit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1_core_preprocessing_and_gor import (
    TUEP_ROOT, META_XLSX, TARGET_SFREQ, ICTAL_BUFFER_SEC, TCP_BIPOLAR_PAIRS, BIPOLAR_NAMES,
    FILTERS, load_and_extract_bipolar, parse_seizure_intervals,
    detect_ied_events_eogveto, compute_gor_window_r, compute_gor_fixed_r
)
from step2_copula_te_multilag import copula_normalize_matrix, _gcmi_te_pair, SOS_IED_BAND

warnings.filterwarnings('ignore')
TAB_DIR = os.path.join(os.environ.get("BIOLOGY_OUT_DIR", "./output"), "tables")
FIG_DIR = os.path.join(os.environ.get("BIOLOGY_OUT_DIR", "./output"), "figures")

# 1. Compute Exact 3D Midpoint Coordinates (in cm) for 18 TCP Bipolar Channels
mont = mne.channels.make_standard_montage('standard_1020')
pos_raw = {k.upper(): v * 100.0 for k, v in mont.get_positions()['ch_pos'].items()}
alias_1020 = {'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8'}
bip_coords = np.zeros((18, 3), dtype=np.float64)
for idx, (a, b, _) in enumerate(TCP_BIPOLAR_PAIRS):
    pa = pos_raw[alias_1020.get(a, a)]
    pb = pos_raw[alias_1020.get(b, b)]
    bip_coords[idx] = 0.5 * (pa + pb)

DIST_CM = np.zeros((18, 18), dtype=np.float64)
for i in range(18):
    for j in range(18):
        DIST_CM[i, j] = np.linalg.norm(bip_coords[i] - bip_coords[j])

# Distance Tiers: 0 = Proximal (<=6.5 cm), 1 = Intermediate (6.5-11.5 cm), 2 = Distal (>11.5 cm)
TIER_MAT = np.zeros((18, 18), dtype=np.int32)
for i in range(18):
    for j in range(18):
        if i == j:
            TIER_MAT[i, j] = -1
        elif DIST_CM[i, j] <= 6.5:
            TIER_MAT[i, j] = 0
        elif DIST_CM[i, j] <= 11.5:
            TIER_MAT[i, j] = 1
        else:
            TIER_MAT[i, j] = 2


@njit(fastmath=True)
def compute_tiered_copula_eff_te(z_mat, src_idx, tier_mat, lag, n_surr):
    n_ch, n_pts = z_mat.shape
    zx = z_mat[src_idx]
    sums = np.zeros(3, dtype=np.float64)
    cnts = np.zeros(3, dtype=np.int32)
    min_shift = max(15, n_pts // 5)
    span_shift = max(10, n_pts - 2 * min_shift)

    for j in range(n_ch):
        t_id = tier_mat[src_idx, j]
        if t_id < 0:
            continue
        zy = z_mat[j]
        raw_xy = _gcmi_te_pair(zx, zy, lag)
        raw_yx = _gcmi_te_pair(zy, zx, lag)
        s_xy, s_yx = 0.0, 0.0
        for s in range(n_surr):
            sh = min_shift + ((s * 17 + j * 7) % span_shift)
            zx_s = np.empty(n_pts, dtype=np.float64)
            zy_s = np.empty(n_pts, dtype=np.float64)
            for t in range(n_pts):
                ts = t + sh
                if ts >= n_pts:
                    ts -= n_pts
                zx_s[t] = zx[ts]
                zy_s[t] = zy[ts]
            s_xy += _gcmi_te_pair(zx_s, zy, lag)
            s_yx += _gcmi_te_pair(zy_s, zx, lag)
        s_xy /= float(n_surr)
        s_yx /= float(n_surr)
        sums[t_id] += (raw_xy - s_xy) - (raw_yx - s_yx)
        cnts[t_id] += 1

    out = np.empty(3, dtype=np.float64)
    for k in range(3):
        out[k] = sums[k] / cnts[k] if cnts[k] > 0 else np.nan
    return out


def worker_spatial(row_tuple):
    edf_path, subj_id, sess_id = row_tuple
    bip, _, _, _ = load_and_extract_bipolar(edf_path)
    if bip is None:
        return []
    bip = signal.sosfiltfilt(FILTERS['n60'], bip, axis=1)
    bip = signal.sosfiltfilt(FILTERS['n120'], bip, axis=1)
    n_ch, n_times = bip.shape
    valid_mask = np.ones(n_times, dtype=bool)
    for (t0, t1) in parse_seizure_intervals(edf_path):
        valid_mask[max(0, int((t0 - ICTAL_BUFFER_SEC)*250)): min(n_times, int((t1 + ICTAL_BUFFER_SEC)*250))] = False

    _, _, _, locked_events, _ = detect_ied_events_eogveto(bip, valid_mask, TARGET_SFREQ)
    if not locked_events:
        return []

    gam = signal.sosfiltfilt(FILTERS['g30_80'], bip, axis=1)
    ied_b = signal.sosfiltfilt(SOS_IED_BAND, bip, axis=1)

    n_win_all = n_times // 500
    fixed_r = np.zeros(n_ch, dtype=np.float64)
    for c in range(n_ch):
        fixed_r[c] = 0.2 * np.median(np.std(gam[c, :n_win_all * 500].reshape(n_win_all, 500), axis=1))

    eval_evs = [locked_events[i] for i in np.linspace(0, len(locked_events)-1, 50, dtype=int)] if len(locked_events) > 50 else locked_events
    recs = []
    for (t_pk, c_idx, _) in eval_evs:
        r = {'Subject_ID': subj_id, 'Session_ID': sess_id, 'Channel_Idx': c_idx}
        # 500 ms windows for Tiered Copula Effective TE (Lag 5 = 20 ms, 4-45 Hz)
        w500 = {'Pre': (t_pk - 312, t_pk - 187), 'Peri': (t_pk - 62, t_pk + 63), 'Post': (t_pk + 187, t_pk + 312)}
        for ph, (s, e) in w500.items():
            zm = copula_normalize_matrix(ied_b[:, s:e])
            t_vals = compute_tiered_copula_eff_te(zm, c_idx, TIER_MAT, 5, 20)
            r[f'{ph}_EffTE_Proximal'] = t_vals[0]
            r[f'{ph}_EffTE_Intermediate'] = t_vals[1]
            r[f'{ph}_EffTE_Distal'] = t_vals[2]

        # 2000 ms windows for Surrounding Non-Peak GOR across Distance Tiers (Fixed-r & Window-r)
        w2000 = {'Pre': (t_pk - 750, t_pk - 250), 'Peri': (t_pk - 250, t_pk + 250), 'Post': (t_pk + 250, t_pk + 750)}
        for ph, (s, e) in w2000.items():
            seg_g = gam[:, s:e]
            for t_id, t_nm in [(0, 'Proximal'), (1, 'Intermediate'), (2, 'Distal')]:
                t_chs = [j for j in range(n_ch) if TIER_MAT[c_idx, j] == t_id]
                gw = [compute_gor_window_r(seg_g[j]) for j in t_chs]
                gf = [compute_gor_fixed_r(seg_g[j], fixed_r[j]) for j in t_chs]
                gw = [v for v in gw if not np.isnan(v) and v < 5.0]
                gf = [v for v in gf if not np.isnan(v) and v < 5.0]
                r[f'{ph}_NonEZ_GOR_winSD_{t_nm}'] = float(np.mean(gw)) if gw else np.nan
                r[f'{ph}_NonEZ_GOR_fixSD_{t_nm}'] = float(np.mean(gf)) if gf else np.nan
        recs.append(r)
    return recs


def main():
    t0 = time.time()
    _z = copula_normalize_matrix(np.random.randn(18, 125))
    _ = compute_tiered_copula_eff_te(_z, 0, TIER_MAT, 5, 2)

    # A. Clinical History & Comorbidities from metadata_v00r.xlsx (Clinical History & Comorbidities)
    df_meta = pd.read_excel(META_XLSX)
    df_meta['Subject_ID'] = df_meta['Subject ID'].astype(str).apply(lambda s: s.split('_')[0].strip())
    df_subj = pd.read_csv(os.path.join(TAB_DIR, "Subject_Level_Master_Cohort.csv"))
    clin_cols = ['Electrographic Seizure', 'Clinical Seizure', 'Stroke', 'TBI', "Alzheimer's", 'Dementia', 'Depression', 'Anxiety']
    subj_clin = df_meta.groupby('Subject_ID')[clin_cols].apply(lambda g: (g == 'Y').any()).reset_index()
    m_clin = pd.merge(df_subj[['Subject_ID', 'Group']], subj_clin, on='Subject_ID', how='left')

    clin_rows = []
    for cc in clin_cols:
        ep_y = int(m_clin[m_clin['Group'] == 'Epilepsy'][cc].sum())
        ne_y = int(m_clin[m_clin['Group'] == 'NonEpilepsy_Referral'][cc].sum())
        _, p_f = stats.fisher_exact([[ep_y, 100 - ep_y], [ne_y, 100 - ne_y]])
        clin_rows.append({'Clinical_Variable': cc, 'Epilepsy_N100': f"{ep_y} ({ep_y}%)", 'NonEpilepsy_N100': f"{ne_y} ({ne_y}%)", 'Fisher_p': p_f})
    df_clin_out = pd.DataFrame(clin_rows)
    df_clin_out.to_csv(os.path.join(TAB_DIR, "Clinical_History_Comorbidities_N200.csv"), index=False)
    print("=== 1. CLINICAL HISTORY & COMORBIDITIES (N=200) ===")
    print(df_clin_out.to_string(index=False))

    # B. EZ vs Non-EZ Correlation & Anatomical Location Effect on GOR (Inter-Regional Coupling & Regional Controls)
    df_bg = pd.read_csv(os.path.join(TAB_DIR, "SpikeFree_Background_GOR_SubjectLevel.csv"))
    ep_bg = pd.merge(df_bg[df_bg['Group'] == 'Epilepsy'], df_subj[['Subject_ID', 'Dominant_Region']], on='Subject_ID')
    r_p, p_p = stats.pearsonr(ep_bg['Dom_GOR_30_80'], ep_bg['Other_GOR_30_80'])
    r_s, p_s = stats.spearmanr(ep_bg['Dom_GOR_30_80'], ep_bg['Other_GOR_30_80'])
    print(f"\n=== 2. SPIKE-FREE GOR CORRELATION & LOCATION EFFECT (n={len(ep_bg)}) ===")
    print(f"Dom vs Other GOR Correlation: Pearson r = {r_p:.4f} (p = {p_p:.4e}), Spearman rho = {r_s:.4f} (p = {p_s:.4e})")
    reg_groups = [g['Dom_GOR_30_80'].values for _, g in ep_bg.groupby('Dominant_Region') if len(g) >= 2]
    f_loc, p_loc_anova = stats.f_oneway(*reg_groups)
    h_loc, p_loc_kw = stats.kruskal(*reg_groups)
    print(f"Effect of Dominant Region on Focal GOR: One-way ANOVA F = {f_loc:.3f} (p = {p_loc_anova:.4f}), Kruskal-Wallis H = {h_loc:.3f} (p = {p_loc_kw:.4f})")
    print(ep_bg.groupby('Dominant_Region')['Dom_GOR_30_80'].agg(['count', 'mean', 'std']).to_string())

    # C. Unifocal/Unilateral vs Bilateral/Multifocal Breakdown (Unilateral vs. Multifocal Distribution)
    df_ev = pd.read_csv(os.path.join(TAB_DIR, "Event_Level_PeriIED_and_Controls_Master.csv"))
    ep_ev = df_ev[(df_ev['Group'] == 'Epilepsy') & (df_ev['Trigger_Type'] == 'IED')].copy()
    left_chs = {0, 1, 2, 3, 8, 9, 10, 11}
    right_chs = {4, 5, 6, 7, 12, 13, 14, 15}

    focality_rows = []
    for sid, g in ep_ev.groupby('Subject_ID'):
        tot = len(g)
        top_ch_frac = g['Channel_Idx'].value_counts().iloc[0] / tot
        n_l = g['Channel_Idx'].isin(left_chs).sum()
        n_r = g['Channel_Idx'].isin(right_chs).sum()
        lat_ratio = max(n_l, n_r) / max(1, (n_l + n_r))
        is_unilat = int(lat_ratio >= 0.80)
        focality_rows.append({'Subject_ID': sid, 'Total_IEDs': tot, 'Primary_Ch_Concentration': top_ch_frac, 'Hemispheric_Laterality': lat_ratio, 'Unilateral_Dominant': is_unilat})
    df_foc = pd.DataFrame(focality_rows)
    df_foc.to_csv(os.path.join(TAB_DIR, "Unilateral_vs_Multifocal_Breakdown.csv"), index=False)
    print(f"\n=== 3. FOCALITY / LATERALITY BREAKDOWN (n={len(df_foc)} Epilepsy Subjects with IEDs) ===")
    print(f"Strictly Unilateral (>=80% single hemisphere): {df_foc['Unilateral_Dominant'].sum()}/{len(df_foc)} ({100*df_foc['Unilateral_Dominant'].mean():.1f}%), Bilateral/Multifocal: {(df_foc['Unilateral_Dominant']==0).sum()}/{len(df_foc)}")
    print(f"Median Primary Channel Concentration: {df_foc['Primary_Ch_Concentration'].median():.2f} [IQR {df_foc['Primary_Ch_Concentration'].quantile(0.25):.2f}-{df_foc['Primary_Ch_Concentration'].quantile(0.75):.2f}]")

    # D. Spatial Distance Gradient across Epilepsy Active EDFs (3D Spatial Distance Decay Analysis)
    mf = pd.read_csv(os.path.join(TAB_DIR, "Public_Repository_Full_2821_EDF_Manifest.csv"))
    act_ep = mf[(mf['Status'] == 'Included') & (mf['Group'] == 'Epilepsy') & (mf['Locked_IED_Count'] > 0)]
    tasks = [(r['EDF_Path'], r['Subject_ID'], r['Session_ID']) for _, r in act_ep.iterrows()]
    print(f"\n[*] Computing Spatial Distance Gradient across {len(tasks)} Epilepsy EDFs...")
    sp_rows = []
    with ProcessPoolExecutor(max_workers=20) as ex:
        for res in ex.map(worker_spatial, tasks):
            if res:
                sp_rows.extend(res)
    df_sp = pd.DataFrame(sp_rows)
    df_sp.to_csv(os.path.join(TAB_DIR, "Spatial_Distance_Gradient_Events.csv"), index=False)

    def gee_tier(suf, label):
        cols = [f'Pre_{suf}', f'Peri_{suf}', f'Post_{suf}']
        d = df_sp.dropna(subset=cols).copy()
        lg = pd.melt(d, id_vars=['Subject_ID'], value_vars=cols, var_name='Phase', value_name='Val')
        lg['Phase'] = lg['Phase'].apply(lambda s: s.split('_')[0])
        m1 = smf.gee("Val ~ C(Phase, Treatment(reference='Pre'))", groups="Subject_ID", data=lg, cov_struct=sm.cov_struct.Exchangeable()).fit()
        m2 = smf.gee("Val ~ C(Phase, Treatment(reference='Peri'))", groups="Subject_ID", data=lg, cov_struct=sm.cov_struct.Exchangeable()).fit()
        ku = "C(Phase, Treatment(reference='Pre'))[T.Peri]"
        kd = "C(Phase, Treatment(reference='Peri'))[T.Post]"
        ci = m1.conf_int().loc[ku]
        return {
            'Tier_Metric': label, 'Events_N': len(d),
            'Pre_Mean': float(d[cols[0]].mean()), 'Peri_Mean': float(d[cols[1]].mean()), 'Post_Mean': float(d[cols[2]].mean()),
            'Beta_Peri_Pre': float(m1.params[ku]), 'CI95': f"[{ci[0]:+.5f}, {ci[1]:+.5f}]",
            'p_Peri_Pre': float(m1.pvalues[ku]), 'p_Post_Peri': float(m2.pvalues[kd])
        }

    grad_summary = [
        gee_tier('EffTE_Proximal', 'EffTE (20ms, 4-45Hz) -> Proximal Tier (<=6.5 cm)'),
        gee_tier('EffTE_Intermediate', 'EffTE (20ms, 4-45Hz) -> Intermediate Tier (6.5-11.5 cm)'),
        gee_tier('EffTE_Distal', 'EffTE (20ms, 4-45Hz) -> Distal/Contralateral (>11.5 cm)'),
        gee_tier('NonEZ_GOR_winSD_Proximal', 'Surrounding Non-Peak GOR (winSD) Proximal (<=6.5 cm)'),
        gee_tier('NonEZ_GOR_winSD_Intermediate', 'Surrounding Non-Peak GOR (winSD) Intermediate (6.5-11.5 cm)'),
        gee_tier('NonEZ_GOR_winSD_Distal', 'Surrounding Non-Peak GOR (winSD) Distal (>11.5 cm)'),
        gee_tier('NonEZ_GOR_fixSD_Proximal', 'Surrounding Non-Peak GOR (fixSD) Proximal (<=6.5 cm)'),
        gee_tier('NonEZ_GOR_fixSD_Intermediate', 'Surrounding Non-Peak GOR (fixSD) Intermediate (6.5-11.5 cm)'),
        gee_tier('NonEZ_GOR_fixSD_Distal', 'Surrounding Non-Peak GOR (fixSD) Distal (>11.5 cm)'),
    ]
    df_grad = pd.DataFrame(grad_summary)
    df_grad.to_csv(os.path.join(TAB_DIR, "Spatial_Gradient_Summary.csv"), index=False)
    print(f"\n=== 4. SPATIAL DISTANCE GRADIENT SUMMARY ({time.time()-t0:.1f}s) ===")
    print(df_grad.to_string(index=False))

    #Also check Unilateral-only sensitivity on Primary 20ms Copula EffTE
    df_diag = pd.read_csv(os.path.join(TAB_DIR, "Diagnostic_Window_Band_Estimator_Comparison.csv"))
    uni_sids = set(df_foc[df_foc['Unilateral_Dominant'] == 1]['Subject_ID'])
    ep_uni = df_diag[(df_diag['Group'] == 'Epilepsy') & (df_diag['Trigger_Type'] == 'IED') & (df_diag['Subject_ID'].isin(uni_sids))]
    cols20 = ['Pre_Copula_IED4_45_500ms_lag5', 'Peri_Copula_IED4_45_500ms_lag5', 'Post_Copula_IED4_45_500ms_lag5']
    lg_u = pd.melt(ep_uni.dropna(subset=cols20), id_vars=['Subject_ID'], value_vars=cols20, var_name='P', value_name='V')
    lg_u['P'] = lg_u['P'].apply(lambda s: s.split('_')[0])
    gu = smf.gee("V ~ C(P, Treatment(reference='Pre'))", groups="Subject_ID", data=lg_u, cov_struct=sm.cov_struct.Exchangeable()).fit()
    ku = "C(P, Treatment(reference='Pre'))[T.Peri]"
    print(f"\n[+] Unilateral-Dominant Subset Sensitivity (n={ep_uni['Subject_ID'].nunique()} Subj, {len(ep_uni)} IEDs, 20ms): Beta={gu.params[ku]:+.5f} bits, p={gu.pvalues[ku]:.4e}")

    # Plot Supplementary Figure S2: Spatial Distance Decay Profile
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=600)
    tiers_x = [0, 1, 2]
    t_lbls = ['Proximal\n(≤6.5 cm)', 'Intermediate\n(6.5–11.5 cm)', 'Distal / Contra.\n(>11.5 cm)']
    e_sub = df_grad.iloc[:3]
    b_vals = e_sub['Beta_Peri_Pre'].values
    c_lo = [b_vals[i] - float(e_sub['CI95'].iloc[i].strip('[]').split(',')[0]) for i in range(3)]
    c_hi = [float(e_sub['CI95'].iloc[i].strip('[]').split(',')[1]) - b_vals[i] for i in range(3)]
    ax1.axhline(0.0, color='black', ls='--', lw=0.9)
    ax1.errorbar(tiers_x, b_vals, yerr=[c_lo, c_hi], marker='o', markersize=8, lw=2.3, capsize=5, color='#1B4F72')
    ax1.set_xticks(tiers_x); ax1.set_xticklabels(t_lbls)
    ax1.set_ylabel("Peri minus Pre Surge ΔEffTE (bits, +/- 95% CI)")
    ax1.set_title("A. Spatial Reach of Directed Information Flow (20 ms)", fontweight='bold')
    ax1.grid(ls=':', alpha=0.5)

    g_win = df_grad.iloc[3:6]['Beta_Peri_Pre'].values
    g_fix = df_grad.iloc[6:9]['Beta_Peri_Pre'].values
    ax2.axhline(0.0, color='black', ls='--', lw=0.9)
    ax2.plot(tiers_x, g_win, marker='s', lw=2.2, ls='--', color='#D35400', label='Surrounding GOR (Window-SD r)')
    ax2.plot(tiers_x, g_fix, marker='o', lw=2.2, ls='-', color='#B22222', label='Surrounding GOR (Fixed-Baseline r)')
    ax2.set_xticks(tiers_x); ax2.set_xticklabels(t_lbls)
    ax2.set_ylabel("Peri minus Pre ΔGOR in Non-Peak Channels")
    ax2.set_title("B. Surrounding Network Regularity Response", fontweight='bold')
    ax2.legend(fontsize=9); ax2.grid(ls=':', alpha=0.5)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "FigureS2_Spatial_Distance_Decay_Profile.png"), dpi=600)
    plt.close(fig)
    print("[+] Saved FigureS2_Spatial_Distance_Decay_Profile.png")


if __name__ == '__main__':
    main()
