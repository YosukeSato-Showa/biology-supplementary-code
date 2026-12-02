#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import mne
from scipy import signal, stats
from scipy.special import ndtri
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1_core_preprocessing_and_gor import (
    TARGET_SFREQ, ICTAL_BUFFER_SEC, TCP_BIPOLAR_PAIRS, BIPOLAR_NAMES,
    OCCIPITAL_IDX, FILTERS, load_and_extract_bipolar, parse_seizure_intervals,
    detect_ied_events_eogveto
)

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

BASE_DIR = os.environ.get("BIOLOGY_OUT_DIR", "./output")
TAB_DIR = os.path.join(BASE_DIR, "tables")
R2_DIR = os.path.join(BASE_DIR, "round2_audit")
os.makedirs(R2_DIR, exist_ok=True)

SOS_4_45 = signal.butter(4, [4.0, 45.0], btype="bandpass", fs=TARGET_SFREQ, output="sos")
SOS_4_30 = signal.butter(4, [4.0, 30.0], btype="bandpass", fs=TARGET_SFREQ, output="sos")
SOS_SPK_12_55 = signal.butter(4, [12.0, 55.0], btype="bandpass", fs=TARGET_SFREQ, output="sos")
SOS_BB_1_70 = signal.butter(3, [1.0, 70.0], btype="bandpass", fs=TARGET_SFREQ, output="sos")
SOS_EOG_05_6 = signal.butter(3, [0.5, 6.0], btype="bandpass", fs=TARGET_SFREQ, output="sos")

# 1. Exact 3D Coordinates & Shared-Electrode Matrix across 18 TCP Bipolar Leads
mont = mne.channels.make_standard_montage("standard_1020")
pos_raw = {k.upper(): v * 100.0 for k, v in mont.get_positions()["ch_pos"].items()}
alias_1020 = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
BIP_COORDS = np.zeros((18, 3), dtype=np.float64)
for idx, (a, b, _) in enumerate(TCP_BIPOLAR_PAIRS):
    BIP_COORDS[idx] = 0.5 * (pos_raw[alias_1020.get(a, a)] + pos_raw[alias_1020.get(b, b)])

DIST_CM = np.linalg.norm(BIP_COORDS[:, None, :] - BIP_COORDS[None, :, :], axis=-1)
SHARED_ELEC = np.zeros((18, 18), dtype=bool)
TIER_MAT = np.full((18, 18), -1, dtype=np.int32)
for i in range(18):
    ei = {TCP_BIPOLAR_PAIRS[i][0], TCP_BIPOLAR_PAIRS[i][1]}
    for j in range(18):
        if i == j:
            continue
        ej = {TCP_BIPOLAR_PAIRS[j][0], TCP_BIPOLAR_PAIRS[j][1]}
        SHARED_ELEC[i, j] = (len(ei & ej) > 0)
        if DIST_CM[i, j] <= 6.5:
            TIER_MAT[i, j] = 0
        elif DIST_CM[i, j] <= 11.5:
            TIER_MAT[i, j] = 1
        else:
            TIER_MAT[i, j] = 2

# Precompute deterministic circular-shift index table for N = 125 samples & 20 surrogates
N_WIN = 125
N_SURR = 20
MIN_SH = max(15, N_WIN // 5)
SPAN_SH = max(10, N_WIN - 2 * MIN_SH)
SH_IDX = np.empty((18, 1 + N_SURR, N_WIN), dtype=np.int32)
_base_t = np.arange(N_WIN, dtype=np.int32)
for _j in range(18):
    SH_IDX[_j, 0] = _base_t
    for _s in range(N_SURR):
        _sh = MIN_SH + ((_s * 17 + _j * 7) % SPAN_SH)
        SH_IDX[_j, 1 + _s] = (_base_t + _sh) % N_WIN


def copula_normalize_np(seg):
    n_ch, n_pts = seg.shape
    order = np.argsort(seg, axis=1)
    ranks = np.empty_like(order, dtype=np.float64)
    rows = np.arange(n_ch)[:, None]
    ranks[rows, order] = (np.arange(n_pts, dtype=np.float64) + 1.0) / (n_pts + 1.0)
    z = ndtri(ranks)
    return (z - z.mean(axis=1, keepdims=True)) / (z.std(axis=1, keepdims=True) + 1e-12)


def select_ar_order_bic(z_seg, k_max=8):
    n_ch, N = z_seg.shape
    bics = np.zeros(k_max, dtype=np.float64)
    for k in range(1, k_max + 1):
        m = N - k
        rss_sum = 0.0
        for c in range(n_ch):
            y = z_seg[c, k:]
            X = np.column_stack([z_seg[c, k - j - 1: N - j - 1] for j in range(k)])
            beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            resid = y - X @ beta
            sigma2 = max(1e-12, float(np.mean(resid ** 2)))
            rss_sum += m * np.log(sigma2) + k * np.log(m)
        bics[k - 1] = rss_sum / n_ch
    return int(np.argmin(bics) + 1)


def fast_window_metrics(z_seg, raw_seg, src_idx, tau=5, k_fixed=5, k_bic=5):
    n_ch, N = z_seg.shape
    shared_row = SHARED_ELEC[src_idx]
    tier_row = TIER_MAT[src_idx]
    rms_all = np.sqrt(np.mean(raw_seg ** 2, axis=1)) + 1e-15
    z_rev = z_seg[:, ::-1]

    # Part 1: Vectorized Old 1-pt y[t]
    m_old = N - tau
    a_all = z_seg[:, tau:]
    b_all = z_seg[:, :m_old]
    a_std = (a_all - a_all.mean(axis=1, keepdims=True)) / (a_all.std(axis=1, keepdims=True) + 1e-12)
    b_std = (b_all - b_all.mean(axis=1, keepdims=True)) / (b_all.std(axis=1, keepdims=True) + 1e-12)
    rab_vec = np.sum(a_std * b_std, axis=1) / float(m_old)

    ar_all = z_rev[:, tau:]
    br_all = z_rev[:, :m_old]
    ar_std = (ar_all - ar_all.mean(axis=1, keepdims=True)) / (ar_all.std(axis=1, keepdims=True) + 1e-12)
    br_std = (br_all - br_all.mean(axis=1, keepdims=True)) / (br_all.std(axis=1, keepdims=True) + 1e-12)
    rab_rev_vec = np.sum(ar_std * br_std, axis=1) / float(m_old)

    zx = z_seg[src_idx]
    others = [j for j in range(n_ch) if j != src_idx]

    idx_m = SH_IDX[others, :, :m_old]
    cx = zx[idx_m]
    cx = (cx - cx.mean(axis=2, keepdims=True)) / (cx.std(axis=2, keepdims=True) + 1e-12)

    cy = z_seg[others][:, None, :][np.arange(17)[:, None, None], np.zeros((17, 1 + N_SURR, 1), dtype=int), idx_m]
    cy = (cy - cy.mean(axis=2, keepdims=True)) / (cy.std(axis=2, keepdims=True) + 1e-12)

    aj = a_std[others][:, None, :]
    bj = b_std[others][:, None, :]
    rab_j = rab_vec[others][:, None]
    rac_xy = np.sum(cx * aj, axis=2) / float(m_old)
    rbc_xy = np.sum(cx * bj, axis=2) / float(m_old)
    num_xy = (1.0 - rab_j ** 2) * (1.0 - rbc_xy ** 2)
    den_xy = 1.0 - rab_j ** 2 - rac_xy ** 2 - rbc_xy ** 2 + 2.0 * rab_j * rac_xy * rbc_xy
    te_xy = 0.5 * np.log2(np.where((den_xy > 1e-12) & (num_xy > den_xy), num_xy / np.maximum(den_xy, 1e-12), 1.0))

    asrc = a_std[src_idx][None, None, :]
    bsrc = b_std[src_idx][None, None, :]
    rab_s = rab_vec[src_idx]
    rac_yx = np.sum(cy * asrc, axis=2) / float(m_old)
    rbc_yx = np.sum(cy * bsrc, axis=2) / float(m_old)
    num_yx = (1.0 - rab_s ** 2) * (1.0 - rbc_yx ** 2)
    den_yx = 1.0 - rab_s ** 2 - rac_yx ** 2 - rbc_yx ** 2 + 2.0 * rab_s * rac_yx * rbc_yx
    te_yx = 0.5 * np.log2(np.where((den_yx > 1e-12) & (num_yx > den_yx), num_yx / np.maximum(den_yx, 1e-12), 1.0))

    r_nd_vec = te_xy[:, 0] - te_yx[:, 0]
    s_nd_vec = np.mean(te_xy[:, 1:] - te_yx[:, 1:], axis=1)
    eff_vec = r_nd_vec - s_nd_vec

    cx_r = br_std[src_idx][None, :]
    cy_r = br_std[others]
    rac_xy_r = np.sum(cx_r * ar_std[others], axis=1) / float(m_old)
    rbc_xy_r = np.sum(cx_r * br_std[others], axis=1) / float(m_old)
    rab_jr = rab_rev_vec[others]
    num_xyr = (1.0 - rab_jr ** 2) * (1.0 - rbc_xy_r ** 2)
    den_xyr = 1.0 - rab_jr ** 2 - rac_xy_r ** 2 - rbc_xy_r ** 2 + 2.0 * rab_jr * rac_xy_r * rbc_xy_r
    te_xy_r = 0.5 * np.log2(np.where((den_xyr > 1e-12) & (num_xyr > den_xyr), num_xyr / np.maximum(den_xyr, 1e-12), 1.0))

    rac_yx_r = np.sum(cy_r * ar_std[src_idx][None, :], axis=1) / float(m_old)
    rbc_yx_r = np.sum(cy_r * br_std[src_idx][None, :], axis=1) / float(m_old)
    rab_sr = rab_rev_vec[src_idx]
    num_yxr = (1.0 - rab_sr ** 2) * (1.0 - rbc_yx_r ** 2)
    den_yxr = 1.0 - rab_sr ** 2 - rac_yx_r ** 2 - rbc_yx_r ** 2 + 2.0 * rab_sr * rac_yx_r * rbc_yx_r
    te_yx_r = 0.5 * np.log2(np.where((den_yxr > 1e-12) & (num_yxr > den_yxr), num_yxr / np.maximum(den_yxr, 1e-12), 1.0))
    tr_old_vec = r_nd_vec - (te_xy_r - te_yx_r)

    nosh_mask = ~shared_row[others]
    tiers_o = tier_row[others]

    # Part 2: Exact QR Partial-Correlation Proper Target History y[t-1..t-k]
    def _proper_for_k(k_ord, with_surr=True):
        start = max(tau, k_ord)
        m = N - start
        nosh_chs = [j for j in others if not shared_row[j]]
        act = [src_idx] + nosh_chs
        Qf, eyf, Qr, eyr = {}, {}, {}, {}
        for c in act:
            Bc = np.column_stack([np.ones(m)] + [z_seg[c, start - jj - 1: N - jj - 1] for jj in range(k_ord)])
            Qc, _ = np.linalg.qr(Bc, mode="reduced")
            ec = z_seg[c, start:] - Qc @ (Qc.T @ z_seg[c, start:])
            Qf[c] = Qc
            eyf[c] = ec / (np.linalg.norm(ec) + 1e-15)

            Bcr = np.column_stack([np.ones(m)] + [z_rev[c, start - jj - 1: N - jj - 1] for jj in range(k_ord)])
            Qcr, _ = np.linalg.qr(Bcr, mode="reduced")
            ecr = z_rev[c, start:] - Qcr @ (Qcr.T @ z_rev[c, start:])
            Qr[c] = Qcr
            eyr[c] = ecr / (np.linalg.norm(ecr) + 1e-15)

        n_s_use = (1 + N_SURR) if with_surr else 1
        idx_p = SH_IDX[nosh_chs, :n_s_use, start - tau: N - tau]
        Q_src = Qf[src_idx]; ey_src = eyf[src_idx]
        Qr_src = Qr[src_idx]; eyr_src = eyr[src_idx]
        ux_rev_src = z_rev[src_idx, start - tau: N - tau]

        eff_l, raw_l, surr_l, tr_l = [], [], [], []
        t_dict = {0: [], 1: [], 2: []}
        for ii, j in enumerate(nosh_chs):
            Ux = zx[idx_p[ii]].T
            Uy = z_seg[j][idx_p[ii]].T

            Qj = Qf[j]
            Rx = Ux - Qj @ (Qj.T @ Ux)
            r2_xy = (eyf[j] @ Rx) ** 2 / (np.sum(Rx ** 2, axis=0) + 1e-15)
            pxy = -0.5 * np.log(np.clip(1.0 - r2_xy, 1e-12, 1.0)) / np.log(2.0)

            Ry = Uy - Q_src @ (Q_src.T @ Uy)
            r2_yx = (ey_src @ Ry) ** 2 / (np.sum(Ry ** 2, axis=0) + 1e-15)
            pyx = -0.5 * np.log(np.clip(1.0 - r2_yx, 1e-12, 1.0)) / np.log(2.0)

            rnd = float(pxy[0] - pyx[0])
            snd = float(np.mean(pxy[1:] - pyx[1:])) if with_surr else 0.0
            end = rnd - snd
            raw_l.append(rnd); surr_l.append(snd); eff_l.append(end)
            t_dict[int(tier_row[j])].append(end)

            rx_r = ux_rev_src - Qr[j] @ (Qr[j].T @ ux_rev_src)
            r2_xyr = float((eyr[j] @ rx_r) ** 2 / (np.sum(rx_r ** 2) + 1e-15))
            uy_r = z_rev[j, start - tau: N - tau]
            ry_r = uy_r - Qr_src @ (Qr_src.T @ uy_r)
            r2_yxr = float((eyr_src @ ry_r) ** 2 / (np.sum(ry_r ** 2) + 1e-15))
            nd_rev = (-0.5 * np.log(max(1e-12, 1.0 - r2_xyr)) + 0.5 * np.log(max(1e-12, 1.0 - r2_yxr))) / np.log(2.0)
            tr_l.append(rnd - nd_rev)

        return (
            float(np.mean(eff_l)), float(np.mean(raw_l)), float(np.mean(surr_l)), float(np.mean(tr_l)),
            float(np.mean(t_dict[0])) if t_dict[0] else np.nan,
            float(np.mean(t_dict[1])) if t_dict[1] else np.nan,
            float(np.mean(t_dict[2])) if t_dict[2] else np.nan,
        )

    p5_eff, p5_raw, p5_surr, p5_tr, pt0, pt1, pt2 = _proper_for_k(k_fixed, True)
    pb_eff, _, _, pb_tr, _, _, _ = _proper_for_k(k_bic, True) if k_bic != k_fixed else (p5_eff, p5_raw, p5_surr, p5_tr, pt0, pt1, pt2)
    _, pk1_raw, _, _, _, _, _ = _proper_for_k(1, False)
    _, pk3_raw, _, _, _, _, _ = _proper_for_k(3, False)

    nosh_others = [j for j in others if not shared_row[j]]
    snr_db = float(np.mean(20.0 * np.log10(rms_all[src_idx] / rms_all[nosh_others])))

    return {
        "OldAll_Eff": float(np.mean(eff_vec)),
        "OldNoSh_Eff": float(np.mean(eff_vec[nosh_mask])),
        "OldNoSh_Raw": float(np.mean(r_nd_vec[nosh_mask])),
        "OldNoSh_Surr": float(np.mean(s_nd_vec[nosh_mask])),
        "OldNoSh_TR": float(np.mean(tr_old_vec[nosh_mask])),
        "PropK1_Raw": pk1_raw,
        "PropK3_Raw": pk3_raw,
        "PropK5_Eff": p5_eff, "PropK5_Raw": p5_raw, "PropK5_Surr": p5_surr, "PropK5_TR": p5_tr,
        "PropBIC_Eff": pb_eff, "PropBIC_TR": pb_tr,
        "TierAll_Prox": float(np.mean(eff_vec[tiers_o == 0])) if np.any(tiers_o == 0) else np.nan,
        "TierAll_Int": float(np.mean(eff_vec[tiers_o == 1])) if np.any(tiers_o == 1) else np.nan,
        "TierAll_Dist": float(np.mean(eff_vec[tiers_o == 2])) if np.any(tiers_o == 2) else np.nan,
        "TierNoSh_Prox": float(np.mean(eff_vec[nosh_mask & (tiers_o == 0)])) if np.any(nosh_mask & (tiers_o == 0)) else np.nan,
        "TierNoSh_Int": float(np.mean(eff_vec[nosh_mask & (tiers_o == 1)])) if np.any(nosh_mask & (tiers_o == 1)) else np.nan,
        "TierNoSh_Dist": float(np.mean(eff_vec[nosh_mask & (tiers_o == 2)])) if np.any(nosh_mask & (tiers_o == 2)) else np.nan,
        "PropTierNoSh_Prox": pt0, "PropTierNoSh_Int": pt1, "PropTierNoSh_Dist": pt2,
        "SNR_Ratio_dB": snr_db,
    }


def extract_spike_morphology(sig_spk, sig_bb, t_pk):
    s0 = max(0, t_pk - 25)
    s1 = min(len(sig_spk), t_pk + 26)
    env = np.abs(sig_spk[s0:s1]) * 1e6
    pk_loc = t_pk - s0
    pk_val = env[pk_loc]
    half_v = 0.5 * pk_val
    l_idx = pk_loc
    while l_idx > 0 and env[l_idx] >= half_v:
        l_idx -= 1
    r_idx = pk_loc
    while r_idx < len(env) - 1 and env[r_idx] >= half_v:
        r_idx += 1
    half_width_ms = float(r_idx - l_idx) * (1000.0 / TARGET_SFREQ)

    bb_seg = sig_bb[max(0, t_pk - 15): min(len(sig_bb), t_pk + 16)] * 1e6
    ptp_bb = float(np.ptp(bb_seg))
    steep_uv_ms = float(np.max(np.abs(np.diff(bb_seg))) / 4.0) if len(bb_seg) > 1 else 0.0
    return ptp_bb, half_width_ms, steep_uv_ms


def worker_file_audit(args):
    edf_path, grp, subj_id, sess_id, file_id, subj_dom_ch, ev_rows = args
    bip, _, _, _ = load_and_extract_bipolar(edf_path)
    if bip is None:
        return None
    bip = signal.sosfiltfilt(FILTERS["n60"], bip, axis=1)
    bip = signal.sosfiltfilt(FILTERS["n120"], bip, axis=1)
    n_ch, n_times = bip.shape

    valid_mask = np.ones(n_times, dtype=bool)
    for (t0, t1) in parse_seizure_intervals(edf_path):
        valid_mask[max(0, int((t0 - ICTAL_BUFFER_SEC) * 250)): min(n_times, int((t1 + ICTAL_BUFFER_SEC) * 250))] = False
    if np.sum(valid_mask) < int(16.0 * TARGET_SFREQ):
        return None

    _, _, _, locked_events, any_spk_mask = detect_ied_events_eogveto(bip, valid_mask, TARGET_SFREQ)
    sig_delta = signal.sosfiltfilt(FILTERS["delta"], bip[OCCIPITAL_IDX], axis=1)
    sig_alpha = signal.sosfiltfilt(FILTERS["alpha"], bip[OCCIPITAL_IDX], axis=1)
    eog_slow = np.max(np.abs(signal.sosfiltfilt(SOS_EOG_05_6, bip[[0, 4, 8, 12]], axis=1)), axis=0)

    pts_10s = 2500
    ptr = 0
    n_bg10s_total, n_bg10s_awake = 0, 0
    while ptr + pts_10s <= n_times:
        if np.all(valid_mask[ptr:ptr + pts_10s]) and (not np.any(any_spk_mask[ptr:ptr + pts_10s])) and np.max(eog_slow[ptr:ptr + pts_10s]) <= 110e-6:
            n_bg10s_total += 1
            pa = np.mean(sig_alpha[:, ptr:ptr + pts_10s] ** 2)
            pd_v = np.mean(sig_delta[:, ptr:ptr + pts_10s] ** 2) + 1e-18
            if (pa / pd_v) >= 0.35:
                n_bg10s_awake += 1
            ptr += pts_10s
        else:
            ptr += 500

    ied_events_only = [r for r in ev_rows if r["Trigger_Type"] == "IED"]
    if len(ied_events_only) == 0:
        return {"bg10s_tot": n_bg10s_total, "bg10s_awake": n_bg10s_awake, "grp": grp, "events": [], "bic_orders": []}

    ied_b = signal.sosfiltfilt(SOS_4_45, bip, axis=1)
    spk_b = signal.sosfiltfilt(SOS_SPK_12_55, bip, axis=1)
    bb_b = signal.sosfiltfilt(SOS_BB_1_70, bip, axis=1)

    out_evs = []
    bic_orders = []

    for r in ied_events_only:
        t_pk = int(r["Peak_Sample"])
        c_idx = int(r["Channel_Idx"])
        if t_pk < 320 or t_pk + 320 >= n_times:
            continue

        ptp_bb, hw_ms, steep_uv_ms = extract_spike_morphology(spk_b[c_idx], bb_b[c_idx], t_pk)
        adr_ev = float(np.mean(sig_alpha[:, max(0, t_pk - 750): max(1, t_pk - 250)] ** 2) / (np.mean(sig_delta[:, max(0, t_pk - 750): max(1, t_pk - 250)] ** 2) + 1e-18))

        z_peri_chk = copula_normalize_np(ied_b[:, t_pk - 62: t_pk + 63])
        k_bic_ev = select_ar_order_bic(z_peri_chk, k_max=8)
        bic_orders.append(k_bic_ev)

        w500 = {"Pre": (t_pk - 312, t_pk - 187), "Peri": (t_pk - 62, t_pk + 63), "Post": (t_pk + 187, t_pk + 312)}
        ev_rec = {
            "Subject_ID": subj_id, "Session_ID": sess_id, "File_ID": file_id,
            "Group": grp, "Trigger_Type": "IED", "Peak_Sample": t_pk,
            "Channel_Idx": c_idx, "Is_Awake": int(adr_ev >= 0.35), "ADR": adr_ev,
            "Broadband_PtP_uV": ptp_bb, "HalfWidth_ms": hw_ms, "Steepness_uV_ms": steep_uv_ms,
            "BIC_Order_k": k_bic_ev,
        }

        for ph, (s, e) in w500.items():
            raw_seg = ied_b[:, s:e]
            z_seg = copula_normalize_np(raw_seg)
            m_main = fast_window_metrics(z_seg, raw_seg, c_idx, tau=5, k_fixed=5, k_bic=k_bic_ev)
            for k_m, v_m in m_main.items():
                ev_rec[f"{ph}_{k_m}"] = v_m

            for lg in (1, 3, 5, 8):
                if lg == 5:
                    ev_rec[f"{ph}_PropK5_Eff_lag5"] = m_main["PropK5_Eff"]
                    ev_rec[f"{ph}_PropK5_TR_lag5"] = m_main["PropK5_TR"]
                    ev_rec[f"{ph}_OldNoSh_Eff_lag5"] = m_main["OldNoSh_Eff"]
                    ev_rec[f"{ph}_OldNoSh_TR_lag5"] = m_main["OldNoSh_TR"]
                else:
                    m_lg = fast_window_metrics(z_seg, raw_seg, c_idx, tau=lg, k_fixed=5, k_bic=5)
                    ev_rec[f"{ph}_PropK5_Eff_lag{lg}"] = m_lg["PropK5_Eff"]
                    ev_rec[f"{ph}_PropK5_TR_lag{lg}"] = m_lg["PropK5_TR"]
                    ev_rec[f"{ph}_OldNoSh_Eff_lag{lg}"] = m_lg["OldNoSh_Eff"]
                    ev_rec[f"{ph}_OldNoSh_TR_lag{lg}"] = m_lg["OldNoSh_TR"]

        fl1_raw = ied_b[:, t_pk - 163: t_pk - 38]
        fl2_raw = ied_b[:, t_pk + 63: t_pk + 188]
        m_fl1 = fast_window_metrics(copula_normalize_np(fl1_raw), fl1_raw, c_idx, tau=5, k_fixed=5, k_bic=5)
        m_fl2 = fast_window_metrics(copula_normalize_np(fl2_raw), fl2_raw, c_idx, tau=5, k_fixed=5, k_bic=5)
        for k_m in ("OldAll_Eff", "OldNoSh_Eff", "PropK5_Eff", "PropK5_TR"):
            ev_rec[f"SpikeExcised_{k_m}"] = 0.5 * (m_fl1[k_m] + m_fl2[k_m])

        out_evs.append(ev_rec)

    if grp == "Epilepsy":
        clean_bg_mask = ~any_spk_mask.copy()
        for (tp, _, _) in locked_events:
            clean_bg_mask[max(0, tp - 375): min(n_times, tp + 375)] = False
        bg_pts = np.where(clean_bg_mask)[0]
        bg_pts = bg_pts[(bg_pts > 800) & (bg_pts < n_times - 800)]
        if len(bg_pts) > 50:
            fix_ch = int(subj_dom_ch) if subj_dom_ch >= 0 else int(ied_events_only[0]["Channel_Idx"])
            picks = bg_pts[np.linspace(0, len(bg_pts) - 1, min(5, len(ied_events_only)), dtype=int)]
            for rt in picks:
                rt = int(rt)
                if not np.all(clean_bg_mask[rt - 350: rt + 350]):
                    continue
                local_env = np.abs(spk_b[:, rt - 10: rt + 11])
                flat_idx = int(np.argmax(local_env))
                max_apex_ch, loc_off = divmod(flat_idx, local_env.shape[1])
                rt_aligned = rt - 10 + int(loc_off)

                max_ptp_ch = int(np.argmax(np.ptp(ied_b[:, rt - 62: rt + 63], axis=1)))

                w_fix = {"Pre": (rt - 312, rt - 187), "Peri": (rt - 62, rt + 63), "Post": (rt + 187, rt + 312)}
                w_apx = {"Pre": (rt_aligned - 312, rt_aligned - 187), "Peri": (rt_aligned - 62, rt_aligned + 63), "Post": (rt_aligned + 187, rt_aligned + 312)}

                sf_rec = {
                    "Subject_ID": subj_id, "Session_ID": sess_id, "File_ID": file_id,
                    "Group": grp, "Trigger_Type": "Random_SpikeFree", "Peak_Sample": rt,
                    "Channel_Idx": fix_ch, "Is_Awake": 1, "ADR": 1.0,
                    "Broadband_PtP_uV": float(np.ptp(bb_b[max_apex_ch, rt_aligned - 15: rt_aligned + 16]) * 1e6),
                    "HalfWidth_ms": 0.0, "Steepness_uV_ms": 0.0, "BIC_Order_k": 5,
                }
                for ph in ("Pre", "Peri", "Post"):
                    s_f, e_f = w_fix[ph]
                    rf = ied_b[:, s_f:e_f]; zf = copula_normalize_np(rf)
                    mf = fast_window_metrics(zf, rf, fix_ch, tau=5, k_fixed=5, k_bic=5)
                    for k_m in ("OldAll_Eff", "OldNoSh_Eff", "PropK5_Eff", "PropK5_TR", "SNR_Ratio_dB"):
                        sf_rec[f"{ph}_{k_m}"] = mf[k_m]

                    mp = fast_window_metrics(zf, rf, max_ptp_ch, tau=5, k_fixed=5, k_bic=5)
                    for k_m in ("OldAll_Eff", "OldNoSh_Eff", "OldNoSh_TR", "PropK5_Eff", "PropK5_TR", "SNR_Ratio_dB"):
                        sf_rec[f"{ph}_MaxWinPtP_{k_m}"] = mp[k_m]

                    s_a, e_a = w_apx[ph]
                    ra = ied_b[:, s_a:e_a]; za = copula_normalize_np(ra)
                    ma = fast_window_metrics(za, ra, max_apex_ch, tau=5, k_fixed=5, k_bic=5)
                    for k_m in ("OldAll_Eff", "OldNoSh_Eff", "OldNoSh_TR", "PropK5_Eff", "PropK5_TR", "SNR_Ratio_dB"):
                        sf_rec[f"{ph}_MaxApex_{k_m}"] = ma[k_m]

                out_evs.append(sf_rec)

    return {"bg10s_tot": n_bg10s_total, "bg10s_awake": n_bg10s_awake, "grp": grp, "events": out_evs, "bic_orders": bic_orders}


def _sim_worker(seed_and_count):
    seed_val, n_tr = seed_and_count
    rng = np.random.default_rng(seed_val)
    req_uni = sorted(set([p[0] for p in TCP_BIPOLAR_PAIRS] + [p[1] for p in TCP_BIPOLAR_PAIRS]))
    uni_pos = {u: pos_raw[alias_1020.get(u, u)] for u in req_uni}
    t = np.arange(750) / TARGET_SFREQ
    t0 = 1.50
    canonical_spike = -5.5 * np.exp(-0.5 * ((t - t0) / 0.011) ** 2) + 2.2 * np.exp(-0.5 * ((t - (t0 + 0.085)) / 0.055) ** 2)

    rows_sim = []
    for tr in range(n_tr):
        src_lead = req_uni[int(rng.integers(0, len(req_uni)))]
        src_xyz = uni_pos[src_lead] * 0.85
        for scenario in ("Instantaneous_Volume_Conduction", "True_Axonal_Delay_20ms"):
            uni_sig = {}
            for u in req_uni:
                d_cm = float(np.linalg.norm(uni_pos[u] - src_xyz))
                att = 1.0 / (1.0 + (d_cm / 3.5) ** 2)
                wn = rng.standard_normal(750)
                bg = signal.lfilter([1.0], [1.0, -0.82], wn) * 0.45 + 0.35 * rng.standard_normal(750)
                if scenario == "Instantaneous_Volume_Conduction":
                    spk_u = att * canonical_spike
                else:
                    delay_pts = 0 if d_cm < 2.5 else min(8, int(round(3 + 0.35 * d_cm)))
                    spk_u = att * np.roll(canonical_spike, delay_pts)
                uni_sig[u] = spk_u + bg

            bip_sim = np.zeros((18, 750), dtype=np.float64)
            for idx, (a, b, _) in enumerate(TCP_BIPOLAR_PAIRS):
                bip_sim[idx] = uni_sig[a] - uni_sig[b]
            ied_sim = signal.sosfiltfilt(SOS_4_45, bip_sim, axis=1)
            spk_sim = signal.sosfiltfilt(SOS_SPK_12_55, bip_sim, axis=1)
            c_max = int(np.argmax(np.max(np.abs(spk_sim[:, 375 - 15: 375 + 16]), axis=1)))

            for ph_nm, (s, e) in [("Pre", (63, 188)), ("Peri", (313, 438))]:
                raw_w = ied_sim[:, s:e]
                z_w = copula_normalize_np(raw_w)
                for lg in (1, 3, 5, 8):
                    m = fast_window_metrics(z_w, raw_w, c_max, tau=lg, k_fixed=5, k_bic=5)
                    rows_sim.append({
                        "Scenario": scenario, "Phase": ph_nm, "Lag_ms": lg * 4,
                        "OldAll_Eff": m["OldAll_Eff"], "OldNoSh_Eff": m["OldNoSh_Eff"], "OldNoSh_TR": m["OldNoSh_TR"],
                        "PropK5_Eff": m["PropK5_Eff"], "PropK5_TR": m["PropK5_TR"],
                        "TierAll_Prox": m["TierAll_Prox"], "TierNoSh_Prox": m["TierNoSh_Prox"],
                    })
    return rows_sim


def gee_3phase_summary(df_sub, col_base, label):
    cols = [f"Pre_{col_base}", f"Peri_{col_base}", f"Post_{col_base}"]
    d = df_sub.dropna(subset=cols).copy()
    lg = pd.melt(d, id_vars=["Subject_ID"], value_vars=cols, var_name="Phase", value_name="Val")
    lg["Phase"] = lg["Phase"].apply(lambda s: s.split("_")[0])
    m1 = smf.gee("Val ~ C(Phase, Treatment(reference='Pre'))", groups="Subject_ID", data=lg, cov_struct=sm.cov_struct.Exchangeable()).fit()
    m2 = smf.gee("Val ~ C(Phase, Treatment(reference='Peri'))", groups="Subject_ID", data=lg, cov_struct=sm.cov_struct.Exchangeable()).fit()
    m0 = smf.gee("Val ~ 0 + C(Phase)", groups="Subject_ID", data=lg, cov_struct=sm.cov_struct.Exchangeable()).fit()
    ku = "C(Phase, Treatment(reference='Pre'))[T.Peri]"
    kd = "C(Phase, Treatment(reference='Peri'))[T.Post]"
    ci = m1.conf_int().loc[ku]
    return {
        "Model": label, "Subj_N": int(d["Subject_ID"].nunique()), "Events_N": len(d),
        "Pre_Mean": float(m0.params["C(Phase)[Pre]"]),
        "Peri_Mean": float(m0.params["C(Phase)[Peri]"]),
        "Post_Mean": float(m0.params["C(Phase)[Post]"]),
        "p_Peri_vs_Zero": float(m0.pvalues["C(Phase)[Peri]"]),
        "Beta_Peri_Pre": float(m1.params[ku]),
        "CI95_Low": float(ci[0]), "CI95_High": float(ci[1]),
        "p_Peri_Pre": float(m1.pvalues[ku]),
        "Beta_Post_Peri": float(m2.params[kd]),
        "p_Post_Peri": float(m2.pvalues[kd]),
    }


def main():
    t0 = time.time()
    print("[*] Starting Round 2 Complete Vectorized Biophysical & Reproducibility Audit...")

    df_mf = pd.read_csv(os.path.join(TAB_DIR, "Public_Repository_Full_2821_EDF_Manifest.csv"))
    df_subj = pd.read_csv(os.path.join(TAB_DIR, "Subject_Level_Master_Cohort.csv"))
    df_ev_master = pd.read_csv(os.path.join(TAB_DIR, "Event_Level_PeriIED_and_Controls_Master.csv"))
    df_foc = pd.read_csv(os.path.join(TAB_DIR, "Reviewer3_Unilateral_vs_Multifocal_Breakdown.csv"))
    df_diag = pd.read_csv(os.path.join(TAB_DIR, "Diagnostic_Window_Band_Estimator_Comparison.csv"))

    subj_dom_map = dict(zip(df_subj["Subject_ID"], df_subj["Dominant_Channel_Idx"]))

    ev_by_file = {}
    for _, row in df_ev_master.iterrows():
        ev_by_file.setdefault(row["File_ID"], []).append({
            "Peak_Sample": int(row["Peak_Sample"]),
            "Channel_Idx": int(row["Channel_Idx"]),
            "Trigger_Type": str(row["Trigger_Type"]),
        })

    inc_mf = df_mf[df_mf["Status"] == "Included"].copy()
    tasks = []
    for _, r in inc_mf.iterrows():
        fid = r["File_ID"]
        sid = r["Subject_ID"]
        tasks.append((r["EDF_Path"], r["Group"], sid, r["Session_ID"], fid, int(subj_dom_map.get(sid, -1)), ev_by_file.get(fid, [])))

    print(f"[*] Auditing {len(tasks)} included EDFs across 20 parallel workers...")
    bg_tot_ep, bg_awk_ep, bg_tot_ne, bg_awk_ne = 0, 0, 0, 0
    all_evs = []
    all_bics = []
    with ProcessPoolExecutor(max_workers=20) as ex:
        for res in ex.map(worker_file_audit, tasks):
            if res is None:
                continue
            if res["grp"] == "Epilepsy":
                bg_tot_ep += res["bg10s_tot"]; bg_awk_ep += res["bg10s_awake"]
            else:
                bg_tot_ne += res["bg10s_tot"]; bg_awk_ne += res["bg10s_awake"]
            if res["events"]:
                all_evs.extend(res["events"])
            if res["bic_orders"]:
                all_bics.extend(res["bic_orders"])

    df_r2 = pd.DataFrame(all_evs)
    df_r2.to_csv(os.path.join(R2_DIR, "Round2_Master_Event_Audit.csv"), index=False)
    print(f"[+] Corpus audit done in {time.time() - t0:.1f}s ({len(df_r2)} event evaluations).")

    t_sim = time.time()
    print("[*] Running 500-trial 18-ch TCP Bipolar Instantaneous Mixing vs True Delay Simulation across 20 workers...")
    sim_chunks = [(20261200 + w, 25) for w in range(20)]
    sim_all = []
    with ProcessPoolExecutor(max_workers=20) as ex:
        for s_res in ex.map(_sim_worker, sim_chunks):
            sim_all.extend(s_res)
    df_sim = pd.DataFrame(sim_all)
    df_sim.to_csv(os.path.join(R2_DIR, "Round2_Simulation_18Ch_SNR_Mixing.csv"), index=False)
    print(f"[+] 500-trial simulation done in {time.time() - t_sim:.1f}s.")

    ep = df_r2[(df_r2["Group"] == "Epilepsy") & (df_r2["Trigger_Type"] == "IED")].copy()
    ne = df_r2[(df_r2["Group"] == "NonEpilepsy_Referral") & (df_r2["Trigger_Type"] == "IED")].copy()
    rnd = df_r2[(df_r2["Group"] == "Epilepsy") & (df_r2["Trigger_Type"] == "Random_SpikeFree")].copy()

    print("\n" + "=" * 92)
    print("=== ROUND 2 AUDIT SUMMARY REPORT ===")
    print("=" * 92)

    bic_arr = np.array(all_bics)
    print(f"\n[Major 2c: Data-Driven BIC Target History Order across {len(bic_arr)} Peri-IED 500-ms windows]")
    print(f"  Median optimal k = {np.median(bic_arr):.1f} [IQR {np.percentile(bic_arr,25):.1f}-{np.percentile(bic_arr,75):.1f}], Mean = {np.mean(bic_arr):.2f}, Mode = {stats.mode(bic_arr, keepdims=True)[0][0]}")
    print("  Distribution of optimal k (1..8):", dict(zip(*np.unique(bic_arr, return_counts=True))))

    comp_rows = [
        gee_3phase_summary(ep, "OldAll_Eff", "1. Original Copula EffTE (k=1 lagged y[t], All 17 ch)"),
        gee_3phase_summary(ep, "OldNoSh_Eff", "2. Copula EffTE (k=1 lagged y[t], Non-Shared Ch Only)"),
        gee_3phase_summary(ep, "OldNoSh_TR",  "3. Time-Reversal Net Drive (Fwd-Rev, k=1 lagged, Non-Shared)"),
        gee_3phase_summary(ep, "PropK1_Raw",  "4. Proper Immediate History k=1 (y[t-1], Non-Shared)"),
        gee_3phase_summary(ep, "PropK3_Raw",  "5. Proper Immediate History k=3 (y[t-1..t-3], Non-Shared)"),
        gee_3phase_summary(ep, "PropK5_Eff",  "6. Proper Immediate History k=5 EffTE (y[t-1..t-5], Non-Shared, 20 Surr)"),
        gee_3phase_summary(ep, "PropK5_TR",   "7. Proper Immediate History k=5 Time-Reversal (Fwd-Rev, Non-Shared)"),
        gee_3phase_summary(ep, "PropBIC_Eff", "8. Proper Per-Window BIC k* EffTE (Non-Shared, 20 Surr)"),
        gee_3phase_summary(ep, "PropBIC_TR",  "9. Proper Per-Window BIC k* Time-Reversal (Fwd-Rev, Non-Shared)"),
        gee_3phase_summary(rnd, "OldAll_Eff",          "10a. Spike-Free: Fixed Dom Ch (Original)"),
        gee_3phase_summary(rnd, "MaxApex_OldAll_Eff",   "10b. Spike-Free: SAME Max-Apex Rule (Original k=1, All 17 ch)"),
        gee_3phase_summary(rnd, "MaxApex_OldNoSh_Eff",  "10c. Spike-Free: SAME Max-Apex Rule (Original k=1, Non-Shared)"),
        gee_3phase_summary(rnd, "MaxApex_PropK5_Eff",   "10d. Spike-Free: SAME Max-Apex Rule (Proper k=5 EffTE, Non-Shared)"),
        gee_3phase_summary(rnd, "MaxApex_PropK5_TR",    "10e. Spike-Free: SAME Max-Apex Rule (Proper k=5 Time-Rev, Non-Shared)"),
        gee_3phase_summary(rnd, "MaxWinPtP_OldAll_Eff", "10f. Spike-Free: Max-Window-PtP Rule (Original k=1, All 17 ch)"),
        gee_3phase_summary(rnd, "MaxWinPtP_PropK5_Eff", "10g. Spike-Free: Max-Window-PtP Rule (Proper k=5 EffTE, Non-Shared)"),
        gee_3phase_summary(ne, "OldAll_Eff",  "11a. Non-Epilepsy Transients (Original k=1, All 17 ch)"),
        gee_3phase_summary(ne, "OldNoSh_Eff", "11b. Non-Epilepsy Transients (Original k=1, Non-Shared)"),
        gee_3phase_summary(ne, "PropK5_Eff",  "11c. Non-Epilepsy Transients (Proper k=5 EffTE, Non-Shared)"),
        gee_3phase_summary(ne, "PropK5_TR",   "11d. Non-Epilepsy Transients (Proper k=5 Time-Rev, Non-Shared)"),
    ]
    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(os.path.join(R2_DIR, "Round2_Core_Estimators_and_MaxAmpControls_GEE.csv"), index=False)
    print("\n[Major 2a, 2c, 2d, 2e: Core Estimators, Proper History, Non-Shared & Max-Amp Controls]")
    print(df_comp[["Model", "Subj_N", "Events_N", "Pre_Mean", "Peri_Mean", "Post_Mean", "p_Peri_vs_Zero", "Beta_Peri_Pre", "CI95_Low", "CI95_High", "p_Peri_Pre"]].to_string(index=False))

    print("\n[Major 2f: Adjusting for Source/Target SNR Ratio (dB) in Subject-Clustered GEE]")
    for col_m, lbl_m in [("OldAll_Eff", "Original All-17ch"), ("OldNoSh_Eff", "Original Non-Shared"), ("PropK5_Eff", "Proper k=5 EffTE Non-Shared"), ("PropK5_TR", "Proper k=5 Time-Reversal")]:
        lg_snr = pd.DataFrame({
            "Subject_ID": np.concatenate([ep["Subject_ID"].values, ep["Subject_ID"].values]),
            "Is_Peri": np.concatenate([np.zeros(len(ep)), np.ones(len(ep))]),
            "SNR_dB": np.concatenate([ep["Pre_SNR_Ratio_dB"].values, ep["Peri_SNR_Ratio_dB"].values]),
            "Val": np.concatenate([ep[f"Pre_{col_m}"].values, ep[f"Peri_{col_m}"].values]),
        }).dropna()
        m_adj = smf.gee("Val ~ Is_Peri + SNR_dB", groups="Subject_ID", data=lg_snr, cov_struct=sm.cov_struct.Exchangeable()).fit()
        ci_p = m_adj.conf_int().loc["Is_Peri"]
        print(f"  {lbl_m:28s} | Adj Beta(Peri-Pre) = {m_adj.params['Is_Peri']:+.5f} [{ci_p[0]:+.5f}, {ci_p[1]:+.5f}] (p={m_adj.pvalues['Is_Peri']:.4e}) | Beta(SNR_dB) = {m_adj.params['SNR_dB']:+.5f} (p={m_adj.pvalues['SNR_dB']:.4e})")

    print("\n[Major 2b: 18-Ch TCP Bipolar Simulation (500 trials) — Peri-minus-Pre & Peri Mean across Lags]")
    sim_piv = df_sim.groupby(["Scenario", "Lag_ms", "Phase"])[["OldAll_Eff", "OldNoSh_Eff", "OldNoSh_TR", "PropK5_Eff", "PropK5_TR", "TierAll_Prox", "TierNoSh_Prox"]].mean()
    for scen in ("Instantaneous_Volume_Conduction", "True_Axonal_Delay_20ms"):
        print(f"  --- {scen} ---")
        for lg_ms in (4, 12, 20, 32):
            pre_r = sim_piv.loc[(scen, lg_ms, "Pre")]
            per_r = sim_piv.loc[(scen, lg_ms, "Peri")]
            print(f"    Lag {lg_ms:2d}ms | OldAll d={per_r['OldAll_Eff']-pre_r['OldAll_Eff']:+.5f} | OldNoSh d={per_r['OldNoSh_Eff']-pre_r['OldNoSh_Eff']:+.5f} | PropK5_Eff d={per_r['PropK5_Eff']-pre_r['PropK5_Eff']:+.5f} | PropK5_TR d={per_r['PropK5_TR']-pre_r['PropK5_TR']:+.5f} | PreProx(All vs NoSh)={pre_r['TierAll_Prox']:+.5f} vs {pre_r['TierNoSh_Prox']:+.5f}")

    print("\n[Major 1a: Spike-Core-Excised & Phase-Specific Raw-vs-Surrogate on Primary 500-ms 4-45 Hz Copula TE (Lag 20ms)]")
    df_f20 = pd.read_csv(os.path.join(TAB_DIR, "Final_Lag20ms_Complete_Sensitivity_Events.csv"))
    ep_f20 = df_f20[(df_f20["Group"] == "Epilepsy") & (df_f20["Trigger_Type"] == "IED")].groupby("Subject_ID")[
        ["Pre_Raw20_4_45", "Pre_Surr20_4_45", "Peri_Raw20_4_45", "Peri_Surr20_4_45", "Post_Raw20_4_45", "Post_Surr20_4_45"]
    ].mean()
    for base_nm in ("OldAll", "OldNoSh", "PropK5"):
        if base_nm == "OldAll":
            p_pre_rs = stats.ttest_rel(ep_f20["Pre_Raw20_4_45"], ep_f20["Pre_Surr20_4_45"])[1]
            p_per_rs = stats.ttest_rel(ep_f20["Peri_Raw20_4_45"], ep_f20["Peri_Surr20_4_45"])[1]
            p_pst_rs = stats.ttest_rel(ep_f20["Post_Raw20_4_45"], ep_f20["Post_Surr20_4_45"])[1]
        else:
            s_rs = ep.groupby("Subject_ID")[[f"Pre_{base_nm}_Raw", f"Pre_{base_nm}_Surr", f"Peri_{base_nm}_Raw", f"Peri_{base_nm}_Surr", f"Post_{base_nm}_Raw", f"Post_{base_nm}_Surr"]].mean()
            p_pre_rs = stats.ttest_rel(s_rs[f"Pre_{base_nm}_Raw"], s_rs[f"Pre_{base_nm}_Surr"])[1]
            p_per_rs = stats.ttest_rel(s_rs[f"Peri_{base_nm}_Raw"], s_rs[f"Peri_{base_nm}_Surr"])[1]
            p_pst_rs = stats.ttest_rel(s_rs[f"Post_{base_nm}_Raw"], s_rs[f"Post_{base_nm}_Surr"])[1]

        lg_exc = pd.DataFrame({
            "Subject_ID": np.concatenate([ep["Subject_ID"].values, ep["Subject_ID"].values]),
            "Is_Exc": np.concatenate([np.zeros(len(ep)), np.ones(len(ep))]),
            "Val": np.concatenate([ep[f"Pre_{base_nm}_Eff"].values, ep[f"SpikeExcised_{base_nm}_Eff"].values]),
        }).dropna()
        g_exc = smf.gee("Val ~ Is_Exc", groups="Subject_ID", data=lg_exc, cov_struct=sm.cov_struct.Exchangeable()).fit()
        s_exc_mean = ep.groupby("Subject_ID")[f"SpikeExcised_{base_nm}_Eff"].mean()
        print(f"  {base_nm:10s} | Subj Paired Raw vs Surr p: Pre={p_pre_rs:.4f}, Peri={p_per_rs:.4f}, Post={p_pst_rs:.4f} | SpikeExcised Mean={ep[f'SpikeExcised_{base_nm}_Eff'].mean():+.6f} bits, GEE vs Pre p={g_exc.pvalues['Is_Exc']:.4f} (1-samp vs 0 p={stats.ttest_1samp(s_exc_mean, 0.0)[1]:.4f})")

    uni_sids = set(df_foc[df_foc["Unilateral_Dominant"] == 1]["Subject_ID"])
    ep_uni = ep[ep["Subject_ID"].isin(uni_sids)].copy()
    print(f"\n[Major 1d: Unilateral-Dominant Subset Sensitivity (n={ep_uni['Subject_ID'].nunique()} subjects, {len(ep_uni)} IEDs)]")
    for col_u in ("OldAll_Eff", "OldNoSh_Eff", "PropK5_Eff", "PropK5_TR"):
        ru = gee_3phase_summary(ep_uni, col_u, f"Unilateral_{col_u}")
        print(f"  {col_u:14s} | Pre={ru['Pre_Mean']:+.5f}, Peri={ru['Peri_Mean']:+.5f}, Post={ru['Post_Mean']:+.5f} | Beta(Peri-Pre)={ru['Beta_Peri_Pre']:+.5f} [{ru['CI95_Low']:+.5f}, {ru['CI95_High']:+.5f}], p={ru['p_Peri_Pre']:.4f}")

    print("\n[Major 1b & Major 5: Group x Peri Interaction — Unmatched vs 1:1 Amplitude+Morphology Matched]")
    comb_m = pd.concat([ep.assign(Is_Ep=1), ne.assign(Is_Ep=0)], ignore_index=True)
    for fc in ("Broadband_PtP_uV", "HalfWidth_ms", "Steepness_uV_ms"):
        v = np.log1p(comb_m[fc].astype(float).values)
        comb_m[f"Z_{fc}"] = (v - np.mean(v)) / (np.std(v) + 1e-12)

    ne_m_pool = comb_m[comb_m["Is_Ep"] == 0].copy().reset_index(drop=True)
    ep_m_pool = comb_m[comb_m["Is_Ep"] == 1].copy().reset_index(drop=True)
    used_ep = set()
    matched_ep_idx, matched_ne_idx = [], []
    z_cols = ["Z_Broadband_PtP_uV", "Z_HalfWidth_ms", "Z_Steepness_uV_ms"]
    ep_z = ep_m_pool[z_cols].to_numpy(dtype=np.float64)
    ne_z = ne_m_pool[z_cols].to_numpy(dtype=np.float64)
    for idx_n in range(len(ne_z)):
        dz = np.sqrt(np.sum((ep_z - ne_z[idx_n:idx_n+1, :]) ** 2, axis=1))
        for cand in np.argsort(dz):
            if int(cand) not in used_ep and dz[cand] <= 0.60:
                used_ep.add(int(cand))
                matched_ne_idx.append(idx_n)
                matched_ep_idx.append(int(cand))
                break

    df_matched_pair = pd.concat([ep_m_pool.iloc[matched_ep_idx], ne_m_pool.iloc[matched_ne_idx]], ignore_index=True)
    print(f"  1:1 Amp+Width+Steepness Matched Events: {len(matched_ep_idx)} Epilepsy IEDs ({ep_m_pool.iloc[matched_ep_idx]['Subject_ID'].nunique()} subj) vs {len(matched_ne_idx)} Referral transients ({ne_m_pool.iloc[matched_ne_idx]['Subject_ID'].nunique()} subj)")
    for fc in ("Broadband_PtP_uV", "HalfWidth_ms", "Steepness_uV_ms"):
        v1 = ep_m_pool.iloc[matched_ep_idx][fc].astype(float); v0 = ne_m_pool.iloc[matched_ne_idx][fc].astype(float)
        smd = (v1.mean() - v0.mean()) / np.sqrt(0.5 * (v1.var() + v0.var()) + 1e-12)
        print(f"    Balance {fc:18s}: Ep={v1.mean():.2f}+/-{v1.std():.2f} vs Ref={v0.mean():.2f}+/-{v0.std():.2f} (SMD={smd:+.3f}, MWU p={stats.mannwhitneyu(v1, v0)[1]:.3f})")

    for ds_lbl, ds_use in [("Unmatched All Events", comb_m), ("1:1 Amp+Morph Matched", df_matched_pair)]:
        print(f"  --- {ds_lbl} ---")
        for col_i in ("OldAll_Eff", "OldNoSh_Eff", "PropK5_Eff", "PropK5_TR"):
            lg_i = pd.melt(ds_use, id_vars=["Subject_ID", "Is_Ep"], value_vars=[f"Pre_{col_i}", f"Peri_{col_i}"], var_name="Ph", value_name="Val").dropna()
            lg_i["Val"] = lg_i["Val"].astype(float)
            lg_i["Is_Peri"] = (lg_i["Ph"] == f"Peri_{col_i}").astype(int)
            gi = smf.gee("Val ~ Is_Ep * Is_Peri", groups="Subject_ID", data=lg_i, cov_struct=sm.cov_struct.Exchangeable()).fit()
            ci_i = gi.conf_int().loc["Is_Ep:Is_Peri"]
            print(f"    {col_i:14s} | Group x Peri Beta = {gi.params['Is_Ep:Is_Peri']:+.5f} [{ci_i[0]:+.5f}, {ci_i[1]:+.5f}] bits, p = {gi.pvalues['Is_Ep:Is_Peri']:.5f}")

    print("\n[Major 6, Major 2d & Major 3: Spatial Tiers With vs Without Shared Electrodes + Distance Trend GEE]")
    for mode_lbl, pref in [("All 17 Ch (Old k=1, Incl. Shared)", "TierAll"), ("Non-Shared Only (Old k=1)", "TierNoSh"), ("Proper k=5 Non-Shared Only", "PropTierNoSh")]:
        print(f"  --- {mode_lbl} ---")
        for t_nm in ("Prox", "Int", "Dist"):
            rt = gee_3phase_summary(ep, f"{pref}_{t_nm}", f"{pref}_{t_nm}")
            print(f"    {t_nm:5s} | N_ev={rt['Events_N']:4d} | Pre={rt['Pre_Mean']:+.5f}, Peri={rt['Peri_Mean']:+.5f}, Post={rt['Post_Mean']:+.5f} | Beta(Peri-Pre)={rt['Beta_Peri_Pre']:+.5f} [{rt['CI95_Low']:+.5f}, {rt['CI95_High']:+.5f}], p={rt['p_Peri_Pre']:.4f}")
        d_tr = pd.DataFrame({
            "Subject_ID": np.tile(ep["Subject_ID"].values, 3),
            "Tier_Ord": np.repeat([0.0, 1.0, 2.0], len(ep)),
            "Surge": np.concatenate([
                ep[f"Peri_{pref}_Prox"].values - ep[f"Pre_{pref}_Prox"].values,
                ep[f"Peri_{pref}_Int"].values - ep[f"Pre_{pref}_Int"].values,
                ep[f"Peri_{pref}_Dist"].values - ep[f"Pre_{pref}_Dist"].values,
            ])
        }).dropna()
        g_lin = smf.gee("Surge ~ Tier_Ord", groups="Subject_ID", data=d_tr, cov_struct=sm.cov_struct.Exchangeable()).fit()
        print(f"    [Linear Distance Trend Slope across Tiers 0->1->2]: {g_lin.params['Tier_Ord']:+.5f} bits/tier, p = {g_lin.pvalues['Tier_Ord']:.4f}")

    print("\n[Major 3: Multiplicity Correction (Holm & BH-FDR) across all 10 Candidate Specifications + Lag Trend Test]")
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

    for m_tag in ("OldNoSh_Eff", "OldNoSh_TR", "PropK5_Eff", "PropK5_TR"):
        print(f"  [Multi-Lag Profile & Polynomial Trend for {m_tag} across 4, 12, 20, 32 ms]:")
        for lg, ms in [(1, 4), (3, 12), (5, 20), (8, 32)]:
            rl = gee_3phase_summary(ep, f"{m_tag}_lag{lg}", f"{m_tag}_{ms}ms")
            print(f"    Lag {ms:2d}ms | Pre={rl['Pre_Mean']:+.5f}, Peri={rl['Peri_Mean']:+.5f} | Beta(Peri-Pre)={rl['Beta_Peri_Pre']:+.5f} [{rl['CI95_Low']:+.5f}, {rl['CI95_High']:+.5f}], p={rl['p_Peri_Pre']:.4f} (Peri vs 0 p={rl['p_Peri_vs_Zero']:.4f})")
        d_lg = pd.DataFrame({
            "Subject_ID": np.tile(ep["Subject_ID"].values, 4),
            "Lag_ms": np.repeat([4.0, 12.0, 20.0, 32.0], len(ep)),
            "Surge": np.concatenate([ep[f"Peri_{m_tag}_lag{lg}"].values - ep[f"Pre_{m_tag}_lag{lg}"].values for lg in (1, 3, 5, 8)])
        }).dropna()
        d_lg["Lag_c"] = (d_lg["Lag_ms"] - 17.0) / 10.0
        d_lg["Lag_c2"] = d_lg["Lag_c"] ** 2
        gl_m = smf.gee("Surge ~ Lag_c + Lag_c2", groups="Subject_ID", data=d_lg, cov_struct=sm.cov_struct.Exchangeable()).fit()
        print(f"    -> Trend: Linear Beta={gl_m.params['Lag_c']:+.5f} (p={gl_m.pvalues['Lag_c']:.4f}), Quadratic Beta={gl_m.params['Lag_c2']:+.5f} (p={gl_m.pvalues['Lag_c2']:.4f})")

    print("\n[Minor 3: Exact Window / Event Removal Counts for Wakefulness (ADR >= 0.35) & GOR >= 5]")
    print(f"  10-s Spike-Free Blocks (Epilepsy): Total={bg_tot_ep}, Awake(>=0.35)={bg_awk_ep}, Removed={bg_tot_ep - bg_awk_ep} ({100*(bg_tot_ep - bg_awk_ep)/max(1,bg_tot_ep):.1f}%)")
    print(f"  10-s Spike-Free Blocks (Referrals): Total={bg_tot_ne}, Awake(>=0.35)={bg_awk_ne}, Removed={bg_tot_ne - bg_awk_ne} ({100*(bg_tot_ne - bg_awk_ne)/max(1,bg_tot_ne):.1f}%)")
    print(f"  Peri-IED Events (Epilepsy): Total={len(ep)}, Awake(>=0.35)={int(ep['Is_Awake'].sum())}, Removed={len(ep)-int(ep['Is_Awake'].sum())} ({100*(len(ep)-int(ep['Is_Awake'].sum()))/len(ep):.1f}%)")

    ep_gor = df_ev_master[(df_ev_master["Group"] == "Epilepsy") & (df_ev_master["Trigger_Type"] == "IED")]
    gor_cols = ["Pre_GOR_winSD_30_80", "Peri_GOR_winSD_30_80", "Post_GOR_winSD_30_80", "Pre_GOR_fixSD_30_80", "Peri_GOR_fixSD_30_80", "Post_GOR_fixSD_30_80"]
    clean_triplets = ep_gor.dropna(subset=gor_cols)
    keep_lt5 = clean_triplets[(clean_triplets[gor_cols] < 5.0).all(axis=1)]
    print(f"  Local 2.0-s GOR Triplets (Epilepsy): Total={len(ep_gor)}, Non-NaN={len(clean_triplets)}, Retained(GOR<5)={len(keep_lt5)}, Removed(GOR>=5 or NaN)={len(ep_gor)-len(keep_lt5)} ({100*(len(ep_gor)-len(keep_lt5))/len(ep_gor):.2f}%)")

    print(f"\n[+] Round 2 complete audit finished in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
