#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time, warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from scipy import signal, stats
import statsmodels.formula.api as smf
from numba import njit

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1_core_preprocessing_and_gor import (
    TARGET_SFREQ, ICTAL_BUFFER_SEC, ADJACENT_DISPLAY_CH, TEMPORAL_MASK,
    FILTERS, load_and_extract_bipolar, parse_seizure_intervals,
    detect_ied_events_eogveto, quantile_symbolize, compute_pairwise_effective_net_drive
)

warnings.filterwarnings('ignore')
TAB_DIR = os.path.join(os.environ.get("BIOLOGY_OUT_DIR", "./output"), "tables")
SOS_IED_BAND = signal.butter(4, [4.0, 45.0], btype='bandpass', fs=TARGET_SFREQ, output='sos')


@njit(fastmath=True)
def _norm_ppf_approx(p):
    # Acklam rational approximation for standard normal quantile (error < 1.15e-9)
    a1, a2, a3, a4, a5, a6 = -39.69683028665376, 220.9460984245205, -275.9285104469687, 138.3577518672690, -30.66479806614716, 2.506628277459239
    b1, b2, b3, b4, b5 = -54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572
    c1, c2, c3, c4, c5, c6 = -0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783
    d1, d2, d3, d4 = 0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = np.sqrt(-2.0 * np.log(p))
        return (((((c1*q+c2)*q+c3)*q+c4)*q+c5)*q+c6) / ((((d1*q+d2)*q+d3)*q+d4)*q+1.0)
    elif p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a1*r+a2)*r+a3)*r+a4)*r+a5)*r+a6)*q / (((((b1*r+b2)*r+b3)*r+b4)*r+b5)*r+1.0)
    else:
        q = np.sqrt(-2.0 * np.log(1.0 - p))
        return -(((((c1*q+c2)*q+c3)*q+c4)*q+c5)*q+c6) / ((((d1*q+d2)*q+d3)*q+d4)*q+1.0)


@njit(fastmath=True)
def copula_normalize_matrix(seg):
    n_ch, n_pts = seg.shape
    out = np.empty((n_ch, n_pts), dtype=np.float64)
    for c in range(n_ch):
        order = np.argsort(seg[c])
        z = np.empty(n_pts, dtype=np.float64)
        for i in range(n_pts):
            z[order[i]] = _norm_ppf_approx((i + 1.0) / (n_pts + 1.0))
        m = np.mean(z)
        s = np.std(z) + 1e-12
        for i in range(n_pts):
            out[c, i] = (z[i] - m) / s
    return out


@njit(fastmath=True)
def _gcmi_te_pair(zx, zy, lag):
    n = len(zx)
    m = n - lag
    if m < 20:
        return 0.0
    # A = y[t+lag], B = y[t], C = x[t]
    a = zy[lag:]
    b = zy[:m]
    c = zx[:m]
    # Standardize slices
    am, bm, cm = np.mean(a), np.mean(b), np.mean(c)
    asd, bsd, csd = np.std(a) + 1e-12, np.std(b) + 1e-12, np.std(c) + 1e-12
    rab, rac, rbc = 0.0, 0.0, 0.0
    for i in range(m):
        ai = (a[i] - am) / asd
        bi = (b[i] - bm) / bsd
        ci = (c[i] - cm) / csd
        rab += ai * bi
        rac += ai * ci
        rbc += bi * ci
    inv_m = 1.0 / float(m)
    rab *= inv_m
    rac *= inv_m
    rbc *= inv_m
    num = (1.0 - rab * rab) * (1.0 - rbc * rbc)
    den = 1.0 - rab * rab - rac * rac - rbc * rbc + 2.0 * rab * rac * rbc
    if den <= 1e-12 or num <= den:
        return 0.0
    return 0.5 * (np.log(num / den) / np.log(2.0))


@njit(fastmath=True)
def compute_copula_effective_net_drive(z_mat, src_idx, lag, n_surr):
    n_ch, n_pts = z_mat.shape
    zx = z_mat[src_idx]
    tot = 0.0
    cnt = 0
    min_shift = max(15, n_pts // 5)
    span_shift = max(10, n_pts - 2 * min_shift)
    for j in range(n_ch):
        if j == src_idx:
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
        tot += (raw_xy - s_xy) - (raw_yx - s_yx)
        cnt += 1
    return tot / cnt if cnt > 0 else 0.0


def eval_file(row_tuple):
    edf_path, grp, subj_id, sess_id, bname = row_tuple
    bip, _, _, st = load_and_extract_bipolar(edf_path)
    if bip is None:
        return []
    bip = signal.sosfiltfilt(FILTERS['n60'], bip, axis=1)
    bip = signal.sosfiltfilt(FILTERS['n120'], bip, axis=1)
    n_ch, n_times = bip.shape
    valid_mask = np.ones(n_times, dtype=bool)
    for (t0, t1) in parse_seizure_intervals(edf_path):
        valid_mask[max(0, int((t0 - ICTAL_BUFFER_SEC)*250)): min(n_times, int((t1 + ICTAL_BUFFER_SEC)*250))] = False

    _, _, _, locked_events, any_spk_mask = detect_ied_events_eogveto(bip, valid_mask, TARGET_SFREQ)
    if not locked_events:
        return []

    gam = signal.sosfiltfilt(FILTERS['g30_80'], bip, axis=1)
    ied_band = signal.sosfiltfilt(SOS_IED_BAND, bip, axis=1)

    if len(locked_events) > 50:
        idx_s = np.linspace(0, len(locked_events) - 1, 50, dtype=int)
        eval_evs = [locked_events[i] for i in idx_s]
    else:
        eval_evs = locked_events

    rng = np.random.default_rng(abs(hash(bname)) % (2**32))
    rows = []

    def measure_all(t_pk, ch_idx, trig_type, ptp_uv):
        non_adj = [c for c in range(n_ch) if c != ch_idx and c != ADJACENT_DISPLAY_CH.get(ch_idx, -1)]
        rand_ch = int(rng.choice(non_adj))
        rec = {
            'Subject_ID': subj_id, 'Session_ID': sess_id, 'Group': grp,
            'Trigger_Type': trig_type, 'Peak_uV': ptp_uv,
            'Is_Temporal': int(TEMPORAL_MASK[ch_idx])
        }
        # 1) 2000 ms windows (-3..-1, -1..+1, +1..+3 s)
        w2000 = {'Pre': (t_pk - 750, t_pk - 250), 'Peri': (t_pk - 250, t_pk + 250), 'Post': (t_pk + 250, t_pk + 750)}
        # 2) 500 ms windows (-1.25..-0.75, -0.25..+0.25, +0.75..+1.25 s = 125 samples)
        w500 = {'Pre': (t_pk - 312, t_pk - 187), 'Peri': (t_pk - 62, t_pk + 63), 'Post': (t_pk + 187, t_pk + 312)}

        for ph in ('Pre', 'Peri', 'Post'):
            # 2000 ms
            s2, e2 = w2000[ph]
            zg2 = copula_normalize_matrix(gam[:, s2:e2])
            zi2 = copula_normalize_matrix(ied_band[:, s2:e2])
            sym4_g2 = np.empty((n_ch, e2 - s2), dtype=np.int32)
            for c in range(n_ch):
                sym4_g2[c] = quantile_symbolize(gam[c, s2:e2], 4)
            rec[f'{ph}_Hist4Bin_Gam_2000ms'], _, _ = compute_pairwise_effective_net_drive(sym4_g2, ch_idx, 3, 4, 15)
            rec[f'{ph}_Copula_Gam_2000ms_lag3'] = compute_copula_effective_net_drive(zg2, ch_idx, 3, 15)
            rec[f'{ph}_Copula_IED4_45_2000ms_lag3'] = compute_copula_effective_net_drive(zi2, ch_idx, 3, 15)

            # 500 ms
            s5, e5 = w500[ph]
            zg5 = copula_normalize_matrix(gam[:, s5:e5])
            zi5 = copula_normalize_matrix(ied_band[:, s5:e5])
            sym4_i5 = np.empty((n_ch, e5 - s5), dtype=np.int32)
            for c in range(n_ch):
                sym4_i5[c] = quantile_symbolize(ied_band[c, s5:e5], 4)
            rec[f'{ph}_Copula_Gam_500ms_lag1'] = compute_copula_effective_net_drive(zg5, ch_idx, 1, 20)
            rec[f'{ph}_Copula_Gam_500ms_lag3'] = compute_copula_effective_net_drive(zg5, ch_idx, 3, 20)
            rec[f'{ph}_Copula_IED4_45_500ms_lag1'] = compute_copula_effective_net_drive(zi5, ch_idx, 1, 20)
            rec[f'{ph}_Copula_IED4_45_500ms_lag3'] = compute_copula_effective_net_drive(zi5, ch_idx, 3, 20)
            rec[f'{ph}_Copula_IED4_45_500ms_lag5'] = compute_copula_effective_net_drive(zi5, ch_idx, 5, 20)
            rec[f'{ph}_Copula_IED4_45_500ms_lag8'] = compute_copula_effective_net_drive(zi5, ch_idx, 8, 20)
            rec[f'{ph}_Hist4Bin_IED4_45_500ms_lag3'], _, _ = compute_pairwise_effective_net_drive(sym4_i5, ch_idx, 3, 4, 20)
            rec[f'{ph}_RandCh_Copula_Gam_500ms_lag3'] = compute_copula_effective_net_drive(zg5, rand_ch, 3, 10)
            rec[f'{ph}_RandCh_Copula_IED4_45_500ms_lag3'] = compute_copula_effective_net_drive(zi5, rand_ch, 3, 10)
        return rec

    for (t_pk, c_idx, ptp_uv) in eval_evs:
        rows.append(measure_all(t_pk, c_idx, 'IED', ptp_uv))

    spkfree = np.where(~any_spk_mask)[0]
    spkfree = spkfree[(spkfree > 800) & (spkfree < n_times - 800)]
    if len(spkfree) > 30:
        for rt in rng.choice(spkfree, size=min(3, len(eval_evs)), replace=False):
            if not np.any(any_spk_mask[rt - 750: rt + 750]):
                rows.append(measure_all(int(rt), eval_evs[0][1], 'Random_SpikeFree', 0.0))
    return rows


def main():
    t0 = time.time()
    # Warm up JIT
    _z = copula_normalize_matrix(np.random.randn(4, 125))
    _ = compute_copula_effective_net_drive(_z, 0, 3, 2)

    mf = pd.read_csv(os.path.join(TAB_DIR, "Public_Repository_Full_2821_EDF_Manifest.csv"))
    act = mf[(mf['Status'] == 'Included') & (mf['Locked_IED_Count'] > 0)]
    tasks = [(r['EDF_Path'], r['Group'], r['Subject_ID'], r['Session_ID'], r['File_ID']) for _, r in act.iterrows()]
    print(f"[*] Evaluating {len(tasks)} active EDF files across Window Size x Estimator x Frequency Band...")

    all_r = []
    with ProcessPoolExecutor(max_workers=20) as ex:
        for res in ex.map(eval_file, tasks):
            if res:
                all_r.extend(res)

    df = pd.DataFrame(all_r)
    df.to_csv(os.path.join(TAB_DIR, "Diagnostic_Window_Band_Estimator_Comparison.csv"), index=False)
    _export_cluster_robust_multilag_table(df, TAB_DIR)
    print(f"[+] Completed in {time.time() - t0:.1f}s ({len(df)} total trigger evaluations).\n")

    ep = df[(df['Group'] == 'Epilepsy') & (df['Trigger_Type'] == 'IED')]
    ne = df[(df['Group'] == 'NonEpilepsy_Referral') & (df['Trigger_Type'] == 'IED')]
    rnd = df[(df['Group'] == 'Epilepsy') & (df['Trigger_Type'] == 'Random_SpikeFree')]

    def lme_row(d_in, suf, label):
        cols = [f'Pre_{suf}', f'Peri_{suf}', f'Post_{suf}']
        d = d_in.dropna(subset=cols).copy()
        lg = pd.melt(d, id_vars=['Subject_ID', 'Session_ID'], value_vars=cols, var_name='Phase', value_name='Val')
        lg['Phase'] = lg['Phase'].apply(lambda s: s.split('_')[0])
        sd = float(lg['Val'].std()) if lg['Val'].std() > 1e-12 else 1.0
        lg['Vs'] = lg['Val'] / sd
        vc = {"Session": "0 + C(Session_ID)"}
        m1 = smf.mixedlm("Vs ~ C(Phase, Treatment(reference='Pre'))", lg, groups=lg["Subject_ID"], vc_formula=vc).fit(reml=True, method=['lbfgs', 'powell'])
        m2 = smf.mixedlm("Vs ~ C(Phase, Treatment(reference='Peri'))", lg, groups=lg["Subject_ID"], vc_formula=vc).fit(reml=True, method=['lbfgs', 'powell'])
        k1 = "C(Phase, Treatment(reference='Pre'))[T.Peri]"
        k2 = "C(Phase, Treatment(reference='Peri'))[T.Post]"
        print(f"{label:48s} | Subj={d['Subject_ID'].nunique():2d} Ev={len(d):4d} | "
              f"Pre={d[cols[0]].mean():+.5f} Peri={d[cols[1]].mean():+.5f} Post={d[cols[2]].mean():+.5f} | "
              f"p(Peri-Pre)={m1.pvalues[k1]:.3e} | p(Post-Peri)={m2.pvalues[k2]:.3e}")

    print("=== 3-LEVEL NESTED LME RESULTS (Events -> Sessions -> Subjects) ===")
    for lbl, d_sub, suf in [
        ("1. 2000ms | Hist-4Bin | Gamma 30-80Hz (Lag 12ms)", ep, "Hist4Bin_Gam_2000ms"),
        ("2. 2000ms | Copula-TE | Gamma 30-80Hz (Lag 12ms)", ep, "Copula_Gam_2000ms_lag3"),
        ("3. 2000ms | Copula-TE | IED 4-45Hz    (Lag 12ms)", ep, "Copula_IED4_45_2000ms_lag3"),
        ("4.  500ms | Copula-TE | Gamma 30-80Hz (Lag  4ms)", ep, "Copula_Gam_500ms_lag1"),
        ("5.  500ms | Copula-TE | Gamma 30-80Hz (Lag 12ms)", ep, "Copula_Gam_500ms_lag3"),
        ("6.  500ms | Copula-TE | IED 4-45Hz    (Lag  4ms)", ep, "Copula_IED4_45_500ms_lag1"),
        ("7.  500ms | Copula-TE | IED 4-45Hz    (Lag 12ms)", ep, "Copula_IED4_45_500ms_lag3"),
        ("8.  500ms | Copula-TE | IED 4-45Hz    (Lag 20ms)", ep, "Copula_IED4_45_500ms_lag5"),
        ("9.  500ms | Copula-TE | IED 4-45Hz    (Lag 32ms)", ep, "Copula_IED4_45_500ms_lag8"),
        ("10. 500ms | Hist-4Bin | IED 4-45Hz    (Lag 12ms)", ep, "Hist4Bin_IED4_45_500ms_lag3"),
        ("Ctrl A: Same-IED RandCh | Gamma 500ms (Lag 12ms)", ep, "RandCh_Copula_Gam_500ms_lag3"),
        ("Ctrl B: Same-IED RandCh | IED 4-45 500ms (12ms) ", ep, "RandCh_Copula_IED4_45_500ms_lag3"),
        ("Ctrl C: SpikeFree Trig  | Gamma 500ms (Lag 12ms)", rnd, "Copula_Gam_500ms_lag3"),
        ("Ctrl D: SpikeFree Trig  | IED 4-45 500ms (12ms) ", rnd, "Copula_IED4_45_500ms_lag3"),
        ("Ctrl E: NonEpilepsy     | Gamma 500ms (Lag 12ms)", ne, "Copula_Gam_500ms_lag3"),
        ("Ctrl F: NonEpilepsy     | IED 4-45 500ms (12ms) ", ne, "Copula_IED4_45_500ms_lag3"),
    ]:
        lme_row(d_sub, suf, lbl)




def _export_cluster_robust_multilag_table(df_in, tab_dir):
    import statsmodels.api as sm
    ep = df_in[(df_in['Group'] == 'Epilepsy') & (df_in['Trigger_Type'] == 'IED')].copy()
    ne = df_in[(df_in['Group'] == 'NonEpilepsy_Referral') & (df_in['Trigger_Type'] == 'IED')].copy()
    q1, q2 = ep['Peak_uV'].quantile([0.15, 0.85])
    ne_m = ne[(ne['Peak_uV'] >= q1) & (ne['Peak_uV'] <= q2)].copy()

    def _gee_row(d_sub, suf, label):
        cols = [f'Pre_{suf}', f'Peri_{suf}', f'Post_{suf}']
        d = d_sub.dropna(subset=cols).copy()
        lg = pd.melt(d, id_vars=['Subject_ID'], value_vars=cols, var_name='Phase', value_name='Val')
        lg['Phase'] = lg['Phase'].apply(lambda s: s.split('_')[0])
        g1 = smf.gee("Val ~ C(Phase, Treatment(reference='Pre'))", groups="Subject_ID", data=lg,
                     cov_struct=sm.cov_struct.Exchangeable()).fit()
        g2 = smf.gee("Val ~ C(Phase, Treatment(reference='Peri'))", groups="Subject_ID", data=lg,
                     cov_struct=sm.cov_struct.Exchangeable()).fit()
        ku = "C(Phase, Treatment(reference='Pre'))[T.Peri]"
        kd = "C(Phase, Treatment(reference='Peri'))[T.Post]"
        ciu = g1.conf_int().loc[ku]
        cid = g2.conf_int().loc[kd]
        return {
            'Analysis': label,
            'Subj_N': int(d['Subject_ID'].nunique()),
            'Events_N': len(d),
            'Beta_Peri_vs_Pre': float(g1.params[ku]),
            'CI95_Peri_vs_Pre': f"[{ciu[0]:+.5f}, {ciu[1]:+.5f}]",
            'ClusterRobust_p_Peri_Pre': float(g1.pvalues[ku]),
            'Beta_Post_vs_Peri': float(g2.params[kd]),
            'CI95_Post_vs_Peri': f"[{cid[0]:+.5f}, {cid[1]:+.5f}]",
            'ClusterRobust_p_Post_Peri': float(g2.pvalues[kd]),
        }

    specs = [
        ("Gamma 30-80Hz Hist-4Bin TE (2000ms, Lag 12ms)", ep, "Hist4Bin_Gam_2000ms"),
        ("Gamma 30-80Hz Copula EffTE (2000ms, Lag 12ms)", ep, "Copula_Gam_2000ms_lag3"),
        ("Gamma 30-80Hz Copula EffTE (500ms, Lag 12ms)", ep, "Copula_Gam_500ms_lag3"),
        ("Cortical IED 4-45Hz Copula EffTE (2000ms, Lag 12ms)", ep, "Copula_IED4_45_2000ms_lag3"),
        ("Cortical IED 4-45Hz Copula EffTE (500ms, Lag 4ms)", ep, "Copula_IED4_45_500ms_lag1"),
        ("Cortical IED 4-45Hz Copula EffTE (500ms, Lag 12ms)", ep, "Copula_IED4_45_500ms_lag3"),
        ("Cortical IED 4-45Hz Copula EffTE (500ms, Lag 20ms) [Peak]", ep, "Copula_IED4_45_500ms_lag5"),
        ("Cortical IED 4-45Hz Copula EffTE (500ms, Lag 32ms)", ep, "Copula_IED4_45_500ms_lag8"),
        ("Ctrl: Same-IED Random Non-Peak Ch (500ms, Lag 12ms)", ep, "RandCh_Copula_IED4_45_500ms_lag3"),
        ("Ctrl: Non-Epilepsy Referral Transients (500ms, Lag 20ms)", ne, "Copula_IED4_45_500ms_lag5"),
        ("Ctrl: Amp-Matched Non-Epilepsy Transients (500ms, Lag 20ms)", ne_m, "Copula_IED4_45_500ms_lag5"),
    ]
    out_df = pd.DataFrame([_gee_row(d_s, sf, lb) for lb, d_s, sf in specs])
    out_df.to_csv(os.path.join(tab_dir, "Table2C_Publication_ClusterRobust_GEE_LME.csv"), index=False)


if __name__ == '__main__':
    main()
