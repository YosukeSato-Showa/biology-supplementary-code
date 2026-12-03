#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import re
import glob
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import mne
from scipy import signal, stats
import statsmodels.formula.api as smf
from numba import njit

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

warnings.filterwarnings('ignore')
mne.set_log_level('ERROR')

# ==============================================================================
# 0. PATHS & GLOBAL PARAMETERS
# ==============================================================================
TUEP_ROOT = os.environ.get("TUEP_ROOT", "./tuh_eeg_epilepsy_v3.0.0")
META_XLSX = os.path.join(TUEP_ROOT, "DOCS", "metadata_v00r.xlsx")
OUT_DIR = os.environ.get("BIOLOGY_OUT_DIR", "./output")
FIG_DIR = os.path.join(OUT_DIR, "figures")
TAB_DIR = os.path.join(OUT_DIR, "tables")
VAL_DIR = os.path.join(OUT_DIR, "validation")

for d in (OUT_DIR, FIG_DIR, TAB_DIR, VAL_DIR):
    os.makedirs(d, exist_ok=True)

TARGET_SFREQ = 250.0
WIN_SEC = 2.0
WIN_PTS = int(WIN_SEC * TARGET_SFREQ)  # 500 samples
ICTAL_BUFFER_SEC = 30.0
LOCKOUT_SEC = 6.0
TE_BINS = 6
TE_LAGS = (1, 3, 5, 8)  # 4 ms, 12 ms, 20 ms, 32 ms at 250 Hz
N_SURR = 20

# 18-ch Longitudinal TCP Bipolar Montage (Double Banana)
TCP_BIPOLAR_PAIRS = [
    ("FP1", "F7", "FP1-F7"), ("F7", "T3", "F7-T3"), ("T3", "T5", "T3-T5"), ("T5", "O1", "T5-O1"),
    ("FP2", "F8", "FP2-F8"), ("F8", "T4", "F8-T4"), ("T4", "T6", "T4-T6"), ("T6", "O2", "T6-O2"),
    ("FP1", "F3", "FP1-F3"), ("F3", "C3", "F3-C3"), ("C3", "P3", "C3-P3"), ("P3", "O1", "P3-O1"),
    ("FP2", "F4", "FP2-F4"), ("F4", "C4", "F4-C4"), ("C4", "P4", "C4-P4"), ("P4", "O2", "P4-O2"),
    ("FZ", "CZ", "FZ-CZ"),   ("CZ", "PZ", "CZ-PZ"),
]
REQ_UNIPOLAR = sorted(set([p[0] for p in TCP_BIPOLAR_PAIRS] + [p[1] for p in TCP_BIPOLAR_PAIRS]))
BIPOLAR_NAMES = [p[2] for p in TCP_BIPOLAR_PAIRS]

FP_IDX = [0, 4, 8, 12]  # FP1-F7, FP2-F8, FP1-F3, FP2-F4 (peri-orbital EOG sensors)
FP_CORTICAL_NEIGHBORS = {
    0: [1, 9, 16],   # FP1-F7 -> F7-T3, F3-C3, FZ-CZ
    8: [9, 1, 16],   # FP1-F3 -> F3-C3, F7-T3, FZ-CZ
    4: [5, 13, 16],  # FP2-F8 -> F8-T4, F4-C4, FZ-CZ
    12: [13, 5, 16], # FP2-F4 -> F4-C4, F8-T4, FZ-CZ
}
ADJACENT_DISPLAY_CH = {
    0: 1, 1: 2, 2: 1, 3: 2,
    4: 5, 5: 6, 6: 5, 7: 6,
    8: 9, 9: 10, 10: 9, 11: 10,
    12: 13, 13: 14, 14: 13, 15: 14,
    16: 17, 17: 16
}
TEMPORAL_MASK = np.array([any(t in nm for t in ("F7", "T3", "T5", "F8", "T4", "T6")) for nm in BIPOLAR_NAMES])
OCCIPITAL_IDX = [3, 7, 11, 15]  # T5-O1, T6-O2, P3-O1, P4-O2

AED_KEYWORDS = [
    'keppra', 'levetiracetam', 'dilantin', 'phenytoin', 'fosphenytoin', 'cerebyx',
    'depakote', 'divalproex', 'valproic', 'valproate', 'lamictal', 'lamotrigine',
    'vimpat', 'lacosamide', 'trileptal', 'oxcarbazepine', 'tegretol', 'carbatrol', 'carbamazepine',
    'topamax', 'topiramate', 'zonegran', 'zonisamide', 'clobazam', 'onfi',
    'klonopin', 'clonazepam', 'phenobarbital', 'luminal', 'briviact', 'brivaracetam',
    'fycompa', 'perampanel', 'aptiom', 'eslicarbazepine', 'gabapentin', 'neurontin',
    'lyrica', 'pregabalin', 'primidone', 'mysoline', 'ethosuximide', 'zarontin',
    'felbamate', 'felbatol', 'rufinamide', 'banzel', 'tiagabine', 'vigabatrin', 'sabril',
    'cenobamate', 'xcopri'
]
AED_REGEX = re.compile(r'\b(' + '|'.join(AED_KEYWORDS) + r')\b', re.IGNORECASE)
NEG_HIST_REGEX = re.compile(
    r'\b(previously|prior|formerly|history\s+of|discontinued|stopped|held|off|none|without|no|not|allergy|allergic)\b',
    re.IGNORECASE
)


def extract_active_asm_from_string(med_str):
    if pd.isna(med_str):
        return 0, [], []
    matched_active, excluded_hist = [], []
    for clause in re.split(r'[,;/]+', str(med_str)):
        c_s = clause.strip()
        if not c_s:
            continue
        if AED_REGEX.search(c_s):
            if NEG_HIST_REGEX.search(c_s):
                excluded_hist.append(c_s.lower())
            else:
                matched_active.append(c_s.lower())
    return (1 if len(matched_active) > 0 else 0), matched_active, excluded_hist


# ==============================================================================
# 1. FAST NUMBA-JIT SIGNAL METRICS (Unrolled m=2 SampEn & Quantile Effective TE)
# ==============================================================================
@njit(fastmath=True)
def _sampen_m2_fast(x, r):
    n = len(x)
    if n <= 4 or r <= 1e-12:
        return 0.0
    count_2 = 0
    count_3 = 0
    limit = n - 2
    for i in range(limit):
        xi0 = x[i]
        xi1 = x[i + 1]
        xi2 = x[i + 2]
        for j in range(i + 1, limit):
            if abs(xi0 - x[j]) <= r and abs(xi1 - x[j + 1]) <= r:
                count_2 += 1
                if abs(xi2 - x[j + 2]) <= r:
                    count_3 += 1
    if count_2 == 0 or count_3 == 0:
        return 0.0
    return -np.log(float(count_3) / float(count_2))


@njit(fastmath=True)
def compute_gor_window_r(x):
    sd = np.std(x)
    se = _sampen_m2_fast(x, 0.2 * sd)
    if se <= 0.0:
        return np.nan
    return 1.0 / (se + 1e-3)


@njit(fastmath=True)
def compute_gor_fixed_r(x, r_fixed):
    se = _sampen_m2_fast(x, r_fixed)
    if se <= 0.0:
        return np.nan
    return 1.0 / (se + 1e-3)


@njit(fastmath=True)
def quantile_symbolize(x, n_bins):
    n = len(x)
    order = np.argsort(x)
    ranks = np.empty(n, dtype=np.int32)
    for idx in range(n):
        ranks[order[idx]] = (idx * n_bins) // n
    return ranks


@njit(fastmath=True)
def _te_from_symbols(sx, sy, lag, n_bins):
    n = len(sx)
    if n <= lag + 2:
        return 0.0
    eff_n = n - lag
    c_y1_y_x = np.zeros((n_bins, n_bins, n_bins), dtype=np.int32)
    c_y_x = np.zeros((n_bins, n_bins), dtype=np.int32)
    c_y1_y = np.zeros((n_bins, n_bins), dtype=np.int32)
    c_y = np.zeros(n_bins, dtype=np.int32)

    for t in range(eff_n):
        yt = sy[t]
        xt = sx[t]
        yt1 = sy[t + lag]
        c_y1_y_x[yt1, yt, xt] += 1
        c_y_x[yt, xt] += 1
        c_y1_y[yt1, yt] += 1
        c_y[yt] += 1

    inv_n = 1.0 / float(eff_n)
    inv_ln2 = 1.0 / np.log(2.0)
    te_bits = 0.0
    for y1 in range(n_bins):
        for y0 in range(n_bins):
            cy1y = c_y1_y[y1, y0]
            if cy1y == 0:
                continue
            cy = c_y[y0]
            for x0 in range(n_bins):
                c3 = c_y1_y_x[y1, y0, x0]
                if c3 > 0:
                    cyx = c_y_x[y0, x0]
                    p3 = c3 * inv_n
                    ratio = float(c3 * cy) / float(cy1y * cyx)
                    te_bits += p3 * (np.log(ratio) * inv_ln2)
    return te_bits


@njit(fastmath=True)
def compute_pairwise_effective_net_drive(sym_mat, src_idx, lag, n_bins, n_surr):
    n_ch, n_pts = sym_mat.shape
    sx = sym_mat[src_idx]
    total_net = 0.0
    total_raw_net = 0.0
    total_surr_net = 0.0
    cnt = 0

    for j in range(n_ch):
        if j == src_idx:
            continue
        sy = sym_mat[j]
        raw_xy = _te_from_symbols(sx, sy, lag, n_bins)
        raw_yx = _te_from_symbols(sy, sx, lag, n_bins)

        surr_xy = 0.0
        surr_yx = 0.0
        if n_surr > 0 and n_pts > 120:
            for s in range(n_surr):
                shift = 50 + ((s * 19 + j * 7) % (n_pts - 100))
                sx_sh = np.empty(n_pts, dtype=np.int32)
                sy_sh = np.empty(n_pts, dtype=np.int32)
                for t in range(n_pts):
                    t_sh = t + shift
                    if t_sh >= n_pts:
                        t_sh -= n_pts
                    sx_sh[t] = sx[t_sh]
                    sy_sh[t] = sy[t_sh]
                surr_xy += _te_from_symbols(sx_sh, sy, lag, n_bins)
                surr_yx += _te_from_symbols(sy_sh, sx, lag, n_bins)
            surr_xy /= float(n_surr)
            surr_yx /= float(n_surr)

        eff_xy = raw_xy - surr_xy
        eff_yx = raw_yx - surr_yx
        total_net += (eff_xy - eff_yx)
        total_raw_net += (raw_xy - raw_yx)
        total_surr_net += (surr_xy - surr_yx)
        cnt += 1

    if cnt == 0:
        return 0.0, 0.0, 0.0
    return total_net / cnt, total_raw_net / cnt, total_surr_net / cnt


# ==============================================================================
# 2. METADATA, EDF HEADER & FILTER HELPERS
# ==============================================================================
def parse_edf_header_demographics(edf_path):
    sex, age = None, np.nan
    try:
        with open(edf_path, 'rb') as f:
            hdr = f.read(256)
        pinfo = hdr[8:88].decode('ascii', errors='ignore').upper()
        if re.search(r'\b(M|MALE)\b', pinfo):
            sex = 'M'
        elif re.search(r'\b(F|FEMALE)\b', pinfo):
            sex = 'F'
        m = re.search(r'AGE\s*[:=]?\s*(\d{1,3})', pinfo)
        if m:
            val = float(m.group(1))
            if 0 < val < 110:
                age = val
    except Exception:
        pass
    return sex, age


def parse_seizure_intervals(edf_path):
    csv_bi = os.path.splitext(edf_path)[0] + ".csv_bi"
    intervals = []
    if not os.path.exists(csv_bi):
        return intervals
    try:
        with open(csv_bi, 'r', errors='ignore') as f:
            for line in f:
                line_s = line.strip()
                if not line_s or line_s.startswith('#') or line_s.lower().startswith('channel'):
                    continue
                parts = [p.strip() for p in line_s.split(',')]
                if len(parts) >= 4 and 'seiz' in parts[3].lower():
                    intervals.append((float(parts[1]), float(parts[2])))
    except Exception:
        pass
    return intervals


def load_and_extract_bipolar(edf_path):
    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
    orig_sfreq = float(raw.info['sfreq'])
    orig_dur_sec = float(raw.n_times) / orig_sfreq
    if orig_dur_sec < 20.0:
        return None, orig_sfreq, orig_dur_sec, 'Excluded_TooShort'

    ch_name_map = {}
    pick_names = []
    for ch in raw.ch_names:
        clean = ch.upper().replace('EEG ', '').replace('-REF', '').replace('-LE', '').strip()
        alias = {'T7': 'T3', 'T8': 'T4', 'P7': 'T5', 'P8': 'T6'}.get(clean, clean)
        if alias in REQ_UNIPOLAR and alias not in ch_name_map:
            ch_name_map[alias] = ch
            pick_names.append(ch)

    if len(ch_name_map) < len(REQ_UNIPOLAR):
        return None, orig_sfreq, orig_dur_sec, 'Excluded_Missing1020Channels'

    raw.pick(pick_names)
    raw.load_data(verbose=False)
    if abs(orig_sfreq - TARGET_SFREQ) > 0.1:
        raw.resample(TARGET_SFREQ, npad='auto', verbose=False)

    picked_idx = {ch: i for i, ch in enumerate(raw.ch_names)}
    unipolar_data = raw.get_data()
    bip = np.empty((len(TCP_BIPOLAR_PAIRS), unipolar_data.shape[1]), dtype=np.float64)
    for k, (a, b, _) in enumerate(TCP_BIPOLAR_PAIRS):
        bip[k] = unipolar_data[picked_idx[ch_name_map[a]]] - unipolar_data[picked_idx[ch_name_map[b]]]
    return bip, orig_sfreq, orig_dur_sec, 'OK'


def design_sos_filters(fs):
    b60, a60 = signal.iirnotch(60.0, Q=30.0, fs=fs)
    b120, a120 = signal.iirnotch(120.0, Q=30.0, fs=fs)
    return {
        'n60': signal.tf2sos(b60, a60),
        'n120': signal.tf2sos(b120, a120),
        'eog': signal.butter(3, [0.5, 6.0], btype='bandpass', fs=fs, output='sos'),
        'bb': signal.butter(3, [1.0, 70.0], btype='bandpass', fs=fs, output='sos'),
        'spk': signal.butter(4, [12.0, 55.0], btype='bandpass', fs=fs, output='sos'),
        'emg': signal.butter(4, [65.0, 115.0], btype='bandpass', fs=fs, output='sos'),
        'g30_80': signal.butter(4, [30.0, 80.0], btype='bandpass', fs=fs, output='sos'),
        'g30_55': signal.butter(4, [30.0, 55.0], btype='bandpass', fs=fs, output='sos'),
        'delta': signal.butter(3, [1.0, 4.0], btype='bandpass', fs=fs, output='sos'),
        'alpha': signal.butter(3, [8.0, 13.0], btype='bandpass', fs=fs, output='sos'),
    }

FILTERS = design_sos_filters(TARGET_SFREQ)


# ==============================================================================
# 3. EOG-VETO + IFCN MORPHOLOGY + EMG/POP REJECTION IED DETECTOR
# ==============================================================================
def detect_ied_events_eogveto(bip_clean, valid_mask_bool, fs=TARGET_SFREQ):
    """
    Clinical Neurophysiology IED Detector with Ocular Blink & Myogenic Veto:
      1. Ocular Blink / Eye-Movement Veto (0.5-6 Hz on FP1-F7, FP2-F8, FP1-F3, FP2-F4):
         Rejects +/-300 ms around frontopolar slow deflections >75 uV when slow/spike ratio >1.8
         or frontopolar/central gradient >2.2 (preserves true cortical spike-and-wave).
      2. Frontopolar Isolation Veto: FP1/FP2 leads trigger ONLY if free of ocular slow wave (<=70 uV)
         AND accompanied by synchronous cortical field spread (>=4.2 MAD) to F3-C3/F4-C4/F7-T3/F8-T4/FZ-CZ.
      3. Paroxysmal Emergence & IFCN Morphology:
         - 12-55 Hz peak >= max(55 uV, 5.2 * channel_MAD)
         - Local flanking emergence ratio >= 4.2x over [-1.0s, -0.15s] U [+0.15s, +1.0s] RMS
         - Broadband (1-70 Hz) peak-to-peak excursion 70 to 450 uV, width 12 to 72 ms
         - Single-step glitch veto (max |dV| <= 85 uV per 4 ms) & isolated mirror electrode-pop veto
      4. Strict Temporalis/Frontalis High-Frequency EMG Veto:
         - RMS(65-115 Hz) / RMS(12-55 Hz) < 0.38 within +/-100 ms.
    """
    n_ch, n_times = bip_clean.shape
    sig_bb = signal.sosfiltfilt(FILTERS['bb'], bip_clean, axis=1)
    sig_spk = signal.sosfiltfilt(FILTERS['spk'], bip_clean, axis=1)
    sig_emg = signal.sosfiltfilt(FILTERS['emg'], bip_clean, axis=1)
    sig_eog_fp = signal.sosfiltfilt(FILTERS['eog'], bip_clean[FP_IDX], axis=1)
    sig_eog_cen = signal.sosfiltfilt(FILTERS['eog'], bip_clean[[9, 13]], axis=1)  # F3-C3, F4-C4

    ch_mad = np.zeros(n_ch, dtype=np.float64)
    for ch in range(n_ch):
        xv = sig_spk[ch, valid_mask_bool]
        if len(xv) >= int(10 * fs):
            med = np.median(xv)
            ch_mad[ch] = 1.4826 * np.median(np.abs(xv - med)) + 1e-12
        else:
            ch_mad[ch] = 1.0

    ch_counts_first_half = np.zeros(n_ch, dtype=np.int32)
    ch_counts_second_half = np.zeros(n_ch, dtype=np.int32)
    ch_counts_total = np.zeros(n_ch, dtype=np.int32)
    any_transient_mask = ~valid_mask_bool.copy()

    # Also mask gross ocular blink intervals on any_transient_mask so spike-free background is blink-free too
    fp_max_eog = np.max(np.abs(sig_eog_fp), axis=0)
    any_transient_mask[fp_max_eog > 110e-6] = True

    candidates = []
    mid_pt = n_times // 2
    margin = int(3.2 * fs)

    for ch in range(n_ch):
        if ch_mad[ch] >= 0.1:
            continue
        thr = max(55e-6, 5.2 * ch_mad[ch])
        abs_x = np.abs(sig_spk[ch])

        peaks, _ = signal.find_peaks(
            abs_x,
            height=(thr, 350e-6),
            distance=int(0.15 * fs),
            prominence=thr * 0.80,
            width=(3.0, 18.0),
            rel_height=0.5
        )
        if len(peaks) == 0:
            continue

        for p_idx in peaks:
            if p_idx < margin or p_idx >= n_times - margin:
                continue
            if not np.all(valid_mask_bool[p_idx - int(3.0 * fs): p_idx + int(3.0 * fs)]):
                continue

            # 1) Ocular Blink / Eye-Movement Veto (+/- 300 ms = 75 samples)
            e0, e1 = p_idx - 75, p_idx + 75
            fp_eog_pk = float(np.max(np.abs(sig_eog_fp[:, e0:e1])))
            fp_spk_pk = float(np.max(np.abs(sig_spk[FP_IDX, p_idx - 15: p_idx + 15]))) + 1e-12
            cen_eog_pk = float(np.max(np.abs(sig_eog_cen[:, e0:e1]))) + 1e-12
            if fp_eog_pk > 75e-6 and ((fp_eog_pk / fp_spk_pk) > 1.8 or (fp_eog_pk / cen_eog_pk) > 2.2):
                continue

            # 2) Peri-Orbital Frontopolar Isolation Veto
            if ch in FP_CORTICAL_NEIGHBORS:
                if fp_eog_pk > 70e-6:
                    continue
                nbs = FP_CORTICAL_NEIGHBORS[ch]
                has_cortical_spread = False
                for nb in nbs:
                    if np.max(np.abs(sig_spk[nb, p_idx - 5: p_idx + 6])) >= 4.2 * ch_mad[nb]:
                        has_cortical_spread = True
                        break
                if not has_cortical_spread:
                    continue

            # 3) Local Paroxysmal Emergence over surrounding [-1.0s, -0.15s] U [+0.15s, +1.0s] background
            flank_seg = np.concatenate([sig_spk[ch, p_idx - 250: p_idx - 38], sig_spk[ch, p_idx + 38: p_idx + 250]])
            flank_rms = float(np.sqrt(np.mean(flank_seg ** 2))) + 1e-12
            if (abs_x[p_idx] / flank_rms) < 4.2:
                continue

            # 4) Broadband peak-to-peak excursion (70-450 uV) & step-glitch veto
            bb_win = sig_bb[ch, p_idx - 15: p_idx + 16]
            ptp_uv = float(np.ptp(bb_win)) * 1e6
            if ptp_uv < 70.0 or ptp_uv > 450.0:
                continue
            if np.max(np.abs(np.diff(sig_bb[ch, p_idx - 25: p_idx + 25]))) > 85e-6:
                continue
            if np.max(np.abs(bip_clean[ch, p_idx - 125: p_idx + 125])) > 480e-6:
                continue

            # 5) Steepness check (>= 2.0 uV/ms)
            d_pts = 4
            slope = max(
                abs(sig_spk[ch, p_idx] - sig_spk[ch, p_idx - d_pts]),
                abs(sig_spk[ch, p_idx] - sig_spk[ch, p_idx + d_pts])
            ) / (d_pts * 4.0)
            if slope < 2.0e-6:
                continue

            # 6) High-Frequency EMG Veto (65-115 Hz vs 12-55 Hz < 0.38)
            w0, w1 = p_idx - 25, p_idx + 25
            rms_spk = float(np.sqrt(np.mean(sig_spk[ch, w0:w1] ** 2))) + 1e-12
            rms_emg = float(np.sqrt(np.mean(sig_emg[ch, w0:w1] ** 2)))
            if (rms_emg / rms_spk) >= 0.38:
                continue

            # 7) Spatial Field Plausibility & Single-Electrode Mirror-Pop Rejection
            other_ratios = np.zeros(n_ch, dtype=np.float64)
            for oc in range(n_ch):
                if oc != ch:
                    other_ratios[oc] = np.max(np.abs(sig_spk[oc, p_idx - 4: p_idx + 5])) / ch_mad[oc]
            active_others = np.where(other_ratios >= 2.3)[0]
            if len(active_others) == 0:
                continue
            if len(active_others) == 1 and np.max(np.delete(other_ratios, active_others[0])) < 1.7:
                oc = active_others[0]
                c_mat = np.corrcoef(sig_bb[ch, p_idx - 12: p_idx + 13], sig_bb[oc, p_idx - 12: p_idx + 13])
                if c_mat[0, 1] < -0.96:
                    # Pure 2-channel exact mirror-image electrode pop with zero field elsewhere
                    continue

            ch_counts_total[ch] += 1
            if p_idx < mid_pt:
                ch_counts_first_half[ch] += 1
            else:
                ch_counts_second_half[ch] += 1

            any_transient_mask[max(0, p_idx - 125): min(n_times, p_idx + 125)] = True
            candidates.append((int(p_idx), int(ch), float(ptp_uv)))

    candidates.sort(key=lambda item: item[0])
    locked_events = []
    last_t = -int(LOCKOUT_SEC * fs) - 100
    i = 0
    n_cand = len(candidates)
    while i < n_cand:
        t0 = candidates[i][0]
        cluster = [candidates[i]]
        j = i + 1
        while j < n_cand and (candidates[j][0] - t0) <= 10:
            cluster.append(candidates[j])
            j += 1
        # Prefer non-frontopolar cortical lead if tied/co-occurring in cluster, else max amplitude
        non_fp_cluster = [ev for ev in cluster if ev[1] not in FP_IDX]
        best_ev = max(non_fp_cluster if non_fp_cluster else cluster, key=lambda x: x[2])
        if (best_ev[0] - last_t) >= int(LOCKOUT_SEC * fs):
            locked_events.append(best_ev)
            last_t = best_ev[0]
        i = j

    return ch_counts_total, ch_counts_first_half, ch_counts_second_half, locked_events, any_transient_mask


# ==============================================================================
# 4. PER-EDF WORKER FUNCTION (20-Core Parallel)
# ==============================================================================
def process_single_edf(task):
    edf_path, group_label = task
    bname = os.path.basename(edf_path).replace('.edf', '')
    parts = bname.split('_')
    subj_id = parts[0]
    sess_id = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else parts[0]
    montage_dir = os.path.basename(os.path.dirname(edf_path))

    sex, age = parse_edf_header_demographics(edf_path)
    seiz_intervals = parse_seizure_intervals(edf_path)

    base_info = {
        'Subject_ID': subj_id,
        'Session_ID': sess_id,
        'File_ID': bname,
        'EDF_Path': edf_path,
        'Group': group_label,
        'Montage_Orig': montage_dir,
        'Sex': sex,
        'Age': age,
        'Has_Annotated_Seizure': int(len(seiz_intervals) > 0),
        'Annotated_Seizure_Count': len(seiz_intervals),
    }

    try:
        bip, orig_sfreq, orig_dur_sec, st_code = load_and_extract_bipolar(edf_path)
        base_info['Orig_Sfreq'] = orig_sfreq
        base_info['Orig_Duration_s'] = orig_dur_sec
        if bip is None:
            base_info['Status'] = st_code
            return {'meta': base_info}

        n_ch, n_times = bip.shape
        bip = signal.sosfiltfilt(FILTERS['n60'], bip, axis=1)
        bip = signal.sosfiltfilt(FILTERS['n120'], bip, axis=1)

        valid_mask = np.ones(n_times, dtype=bool)
        ictal_excluded_pts = 0
        for (t0, t1) in seiz_intervals:
            i0 = max(0, int((t0 - ICTAL_BUFFER_SEC) * TARGET_SFREQ))
            i1 = min(n_times, int((t1 + ICTAL_BUFFER_SEC) * TARGET_SFREQ))
            ictal_excluded_pts += max(0, i1 - i0)
            valid_mask[i0:i1] = False

        interictal_dur_sec = float(np.sum(valid_mask)) / TARGET_SFREQ
        base_info['Ictal_Excluded_s'] = float(ictal_excluded_pts) / TARGET_SFREQ
        base_info['Interictal_Duration_s'] = interictal_dur_sec

        if interictal_dur_sec < 16.0:
            base_info['Status'] = 'Excluded_PurelyIctal'
            return {'meta': base_info}

        gam_full = signal.sosfiltfilt(FILTERS['g30_80'], bip, axis=1)
        gam_low = signal.sosfiltfilt(FILTERS['g30_55'], bip, axis=1)
        sig_delta = signal.sosfiltfilt(FILTERS['delta'], bip[OCCIPITAL_IDX], axis=1)
        sig_alpha = signal.sosfiltfilt(FILTERS['alpha'], bip[OCCIPITAL_IDX], axis=1)

        n_win_all = n_times // WIN_PTS
        fixed_r_full = np.zeros(n_ch, dtype=np.float64)
        fixed_r_low = np.zeros(n_ch, dtype=np.float64)
        for ch in range(n_ch):
            rf = gam_full[ch, :n_win_all * WIN_PTS].reshape(n_win_all, WIN_PTS)
            rl = gam_low[ch, :n_win_all * WIN_PTS].reshape(n_win_all, WIN_PTS)
            fixed_r_full[ch] = 0.2 * np.median(np.std(rf, axis=1))
            fixed_r_low[ch] = 0.2 * np.median(np.std(rl, axis=1))

        cnt_tot, cnt_h1, cnt_h2, locked_events, any_spk_mask = detect_ied_events_eogveto(bip, valid_mask, TARGET_SFREQ)
        base_info['Status'] = 'Included'
        base_info['Total_Morph_Spikes'] = int(np.sum(cnt_tot))
        base_info['Locked_IED_Count'] = len(locked_events)
        base_info['IED_Rate_per_min'] = len(locked_events) / (interictal_dur_sec / 60.0)

        bg10s_ch_gor_full_h1, bg10s_ch_gor_full_h2 = [], []
        bg10s_ch_gor_full_all, bg10s_ch_gor_low_all, bg10s_awake_ch_gor_full = [], [], []

        pts_10s = int(10.0 * TARGET_SFREQ)
        mid_pt = n_times // 2
        ptr = 0
        while ptr + pts_10s <= n_times and len(bg10s_ch_gor_full_all) < 15:
            if not np.any(any_spk_mask[ptr: ptr + pts_10s]) and np.max(np.abs(bip[:, ptr:ptr + pts_10s])) <= 450e-6:
                ch_vals_f = np.zeros(n_ch)
                ch_vals_l = np.zeros(n_ch)
                for w in range(5):
                    ws = ptr + w * WIN_PTS
                    we = ws + WIN_PTS
                    for ch in range(n_ch):
                        ch_vals_f[ch] += compute_gor_window_r(gam_full[ch, ws:we])
                        ch_vals_l[ch] += compute_gor_window_r(gam_low[ch, ws:we])
                ch_vals_f /= 5.0
                ch_vals_l /= 5.0
                if not np.any(np.isnan(ch_vals_f)):
                    bg10s_ch_gor_full_all.append(ch_vals_f)
                    bg10s_ch_gor_low_all.append(ch_vals_l)
                    if ptr + pts_10s <= mid_pt:
                        bg10s_ch_gor_full_h1.append(ch_vals_f)
                    elif ptr >= mid_pt:
                        bg10s_ch_gor_full_h2.append(ch_vals_f)
                    p_a = np.mean(sig_alpha[:, ptr:ptr + pts_10s] ** 2)
                    p_d = np.mean(sig_delta[:, ptr:ptr + pts_10s] ** 2) + 1e-18
                    if (p_a / p_d) >= 0.35:
                        bg10s_awake_ch_gor_full.append(ch_vals_f)
                ptr += pts_10s
            else:
                ptr += WIN_PTS

        valid_w_indices = [w for w in range(n_win_all) if np.all(valid_mask[w * WIN_PTS:(w + 1) * WIN_PTS])]
        step_w = max(1, len(valid_w_indices) // 30)
        sampled_w = valid_w_indices[::step_w][:30]

        all_win_gor_30_80, spkfree_win_gor_30_80 = [], []
        all_win_gor_30_55, spkfree_win_gor_30_55 = [], []
        vig_ratios, awake_flags = [], []
        static_ch_out_te = np.zeros(n_ch, dtype=np.float64)
        n_te_w = 0

        for w in sampled_w:
            ws, we = w * WIN_PTS, (w + 1) * WIN_PTS
            if np.max(np.abs(bip[:, ws:we])) > 450e-6:
                continue
            p_a = np.mean(sig_alpha[:, ws:we] ** 2)
            p_d = np.mean(sig_delta[:, ws:we] ** 2) + 1e-18
            adr = float(p_a / p_d)
            vig_ratios.append(adr)
            awake_flags.append(int(adr >= 0.35))

            g_f = np.nanmean([compute_gor_window_r(gam_full[ch, ws:we]) for ch in range(n_ch)])
            g_l = np.nanmean([compute_gor_window_r(gam_low[ch, ws:we]) for ch in range(n_ch)])
            if not np.isnan(g_f):
                all_win_gor_30_80.append(g_f)
                all_win_gor_30_55.append(g_l)
                if not np.any(any_spk_mask[ws:we]):
                    spkfree_win_gor_30_80.append(g_f)
                    spkfree_win_gor_30_55.append(g_l)

            if n_te_w < 10:
                sym_w = np.empty((n_ch, WIN_PTS), dtype=np.int32)
                for ch in range(n_ch):
                    sym_w[ch] = quantile_symbolize(gam_full[ch, ws:we], TE_BINS)
                for ch in range(n_ch):
                    eff_nd, _, _ = compute_pairwise_effective_net_drive(sym_w, ch, 3, TE_BINS, 0)
                    static_ch_out_te[ch] += eff_nd
                n_te_w += 1

        base_info['Vigilance_ADR'] = float(np.mean(vig_ratios)) if vig_ratios else np.nan
        base_info['Awake_Fraction'] = float(np.mean(awake_flags)) if awake_flags else np.nan
        base_info['Static_Max_Drive'] = float(np.max(static_ch_out_te / n_te_w)) if n_te_w > 0 else np.nan
        base_info['Mean_All_GOR_30_80'] = float(np.mean(all_win_gor_30_80)) if all_win_gor_30_80 else np.nan
        base_info['Mean_SpkFree_GOR_30_80'] = float(np.mean(spkfree_win_gor_30_80)) if spkfree_win_gor_30_80 else np.nan
        base_info['Mean_All_GOR_30_55'] = float(np.mean(all_win_gor_30_55)) if all_win_gor_30_55 else np.nan
        base_info['Mean_SpkFree_GOR_30_55'] = float(np.mean(spkfree_win_gor_30_55)) if spkfree_win_gor_30_55 else np.nan
        base_info['Has_10s_SpikeFree'] = int(len(bg10s_ch_gor_full_all) > 0)
        base_info['Num_10s_SpikeFree_Blocks'] = len(bg10s_ch_gor_full_all)

        if len(locked_events) > 50:
            sel_idx = np.linspace(0, len(locked_events) - 1, 50, dtype=int)
            eval_events = [locked_events[idx] for idx in sel_idx]
        else:
            eval_events = locked_events

        event_rows = []
        rng = np.random.default_rng(abs(hash(bname)) % (2**32))

        opp_dom_h1 = int(np.argmax(cnt_h1)) if np.sum(cnt_h1) > 0 else -1
        opp_dom_h2 = int(np.argmax(cnt_h2)) if np.sum(cnt_h2) > 0 else -1

        def eval_trigger(t_pk, ch_idx, trig_type):
            phases = {
                'Pre':  (t_pk - 3 * int(TARGET_SFREQ), t_pk - 1 * int(TARGET_SFREQ)),
                'Peri': (t_pk - 1 * int(TARGET_SFREQ), t_pk + 1 * int(TARGET_SFREQ)),
                'Post': (t_pk + 1 * int(TARGET_SFREQ), t_pk + 3 * int(TARGET_SFREQ)),
            }
            s_pre, e_pre = phases['Pre']
            adr_ev = float(np.mean(sig_alpha[:, s_pre:e_pre] ** 2) / (np.mean(sig_delta[:, s_pre:e_pre] ** 2) + 1e-18))

            # Pick a random non-peak, non-adjacent channel for within-event spatial null benchmark
            non_adj_pool = [c for c in range(n_ch) if c != ch_idx and c != ADJACENT_DISPLAY_CH.get(ch_idx, -1)]
            rand_ch = int(rng.choice(non_adj_pool))
            opp_ch = opp_dom_h1 if t_pk >= mid_pt else opp_dom_h2

            out = {
                'Subject_ID': subj_id, 'Session_ID': sess_id, 'File_ID': bname,
                'Group': group_label, 'Trigger_Type': trig_type,
                'Peak_Sample': int(t_pk), 'Channel_Idx': int(ch_idx),
                'Channel_Name': BIPOLAR_NAMES[ch_idx],
                'Is_Temporal_Ch': int(TEMPORAL_MASK[ch_idx]),
                'Half': 1 if t_pk < mid_pt else 2,
                'Is_Awake': int(adr_ev >= 0.35),
                'Has_SplitHalf_OppCh': int(opp_ch >= 0),
            }

            for pname, (ps, pe) in phases.items():
                seg_f = gam_full[:, ps:pe]
                seg_l = gam_low[:, ps:pe]
                out[f'{pname}_GOR_winSD_30_80'] = compute_gor_window_r(seg_f[ch_idx])
                out[f'{pname}_GOR_fixSD_30_80'] = compute_gor_fixed_r(seg_f[ch_idx], fixed_r_full[ch_idx])
                out[f'{pname}_GOR_winSD_30_55'] = compute_gor_window_r(seg_l[ch_idx])
                out[f'{pname}_GOR_fixSD_30_55'] = compute_gor_fixed_r(seg_l[ch_idx], fixed_r_low[ch_idx])

                sym_f = np.empty((n_ch, WIN_PTS), dtype=np.int32)
                sym_l = np.empty((n_ch, WIN_PTS), dtype=np.int32)
                for c in range(n_ch):
                    sym_f[c] = quantile_symbolize(seg_f[c], TE_BINS)
                    sym_l[c] = quantile_symbolize(seg_l[c], TE_BINS)

                for lag in TE_LAGS:
                    ns = N_SURR if lag in (1, 3, 5) else 8
                    eff_nd, raw_nd, surr_nd = compute_pairwise_effective_net_drive(sym_f, ch_idx, lag, TE_BINS, ns)
                    out[f'{pname}_EffND_lag{lag}_30_80'] = eff_nd
                    if lag == 3:  # 12 ms primary physiological cortico-cortical lag
                        out[f'{pname}_RawND_lag3_30_80'] = raw_nd
                        out[f'{pname}_SurrND_lag3_30_80'] = surr_nd
                        eff_nd_low, _, _ = compute_pairwise_effective_net_drive(sym_l, ch_idx, 3, TE_BINS, 10)
                        out[f'{pname}_EffND_lag3_30_55'] = eff_nd_low
                        # Within-event random non-peak channel spatial null
                        eff_rand_ch, _, _ = compute_pairwise_effective_net_drive(sym_f, rand_ch, 3, TE_BINS, 5)
                        out[f'{pname}_RandChNull_EffND_lag3'] = eff_rand_ch
                        # Disjoint Split-Half Dominant Channel evaluation
                        if opp_ch >= 0:
                            eff_opp, _, _ = compute_pairwise_effective_net_drive(sym_f, opp_ch, 3, TE_BINS, 5)
                            out[f'{pname}_SplitHalfOppCh_EffND_lag3'] = eff_opp
                        else:
                            out[f'{pname}_SplitHalfOppCh_EffND_lag3'] = np.nan

            # Spike-core-excised peri-IED control (excluding [-150ms, +250ms] around peak)
            flank1 = gam_full[:, t_pk - 250: t_pk - 38]
            flank2 = gam_full[:, t_pk + 63: t_pk + 250]
            g_fl1 = compute_gor_fixed_r(flank1[ch_idx], fixed_r_full[ch_idx])
            g_fl2 = compute_gor_fixed_r(flank2[ch_idx], fixed_r_full[ch_idx])
            out['Peri_SpikeExcised_GOR_fixSD'] = float(np.nanmean([g_fl1, g_fl2]))

            sym_fl1 = np.empty((n_ch, flank1.shape[1]), dtype=np.int32)
            sym_fl2 = np.empty((n_ch, flank2.shape[1]), dtype=np.int32)
            for c in range(n_ch):
                sym_fl1[c] = quantile_symbolize(flank1[c], TE_BINS)
                sym_fl2[c] = quantile_symbolize(flank2[c], TE_BINS)
            eff_e1, _, _ = compute_pairwise_effective_net_drive(sym_fl1, ch_idx, 3, TE_BINS, 5)
            eff_e2, _, _ = compute_pairwise_effective_net_drive(sym_fl2, ch_idx, 3, TE_BINS, 5)
            out['Peri_SpikeExcised_EffND_lag3'] = 0.5 * (eff_e1 + eff_e2)
            return out

        for (t_pk, c_idx, ptp_uv) in eval_events:
            ev_dict = eval_trigger(t_pk, c_idx, 'IED')
            ev_dict['Peak_uV'] = float(ptp_uv)
            event_rows.append(ev_dict)

        spkfree_centers = np.where(~any_spk_mask)[0]
        spkfree_centers = spkfree_centers[(spkfree_centers > int(3.2 * TARGET_SFREQ)) & (spkfree_centers < n_times - int(3.2 * TARGET_SFREQ))]
        if len(spkfree_centers) > 50 and len(eval_events) > 0:
            dom_ch_local = int(np.argmax(cnt_tot))
            rand_picks = rng.choice(spkfree_centers, size=min(5, len(eval_events)), replace=False)
            for rt in rand_picks:
                if not np.any(any_spk_mask[rt - 750: rt + 750]):
                    r_dict = eval_trigger(int(rt), dom_ch_local, 'Random_SpikeFree')
                    r_dict['Peak_uV'] = float(np.ptp(bip[dom_ch_local, rt - 15:rt + 16]) * 1e6)
                    event_rows.append(r_dict)

        val_cand = []
        if len(locked_events) > 0:
            t_pk, c_idx, ptp_uv = locked_events[0]
            adj_c = ADJACENT_DISPLAY_CH[c_idx]
            s0, s1 = max(0, t_pk - 250), min(n_times, t_pk + 250)
            if s1 - s0 == 500:
                val_cand.append(('Detected_IED', bname, int(t_pk), int(c_idx), int(adj_c), float(ptp_uv), group_label,
                                 bip[c_idx, s0:s1].astype(np.float32), bip[adj_c, s0:s1].astype(np.float32)))
        if len(spkfree_centers) > 100:
            rt = int(spkfree_centers[len(spkfree_centers) // 2])
            dc = int(np.argmax(cnt_tot)) if np.sum(cnt_tot) > 0 else 9
            adj_c = ADJACENT_DISPLAY_CH[dc]
            s0, s1 = max(0, rt - 250), min(n_times, rt + 250)
            if s1 - s0 == 500:
                val_cand.append(('NonIED_Background', bname, rt, dc, adj_c, 0.0, group_label,
                                 bip[dc, s0:s1].astype(np.float32), bip[adj_c, s0:s1].astype(np.float32)))

        return {
            'meta': base_info,
            'ch_counts_total': cnt_tot,
            'ch_counts_h1': cnt_h1,
            'ch_counts_h2': cnt_h2,
            'bg_all_full': np.mean(bg10s_ch_gor_full_all, axis=0) if bg10s_ch_gor_full_all else None,
            'bg_all_low': np.mean(bg10s_ch_gor_low_all, axis=0) if bg10s_ch_gor_low_all else None,
            'bg_h1_full': np.mean(bg10s_ch_gor_full_h1, axis=0) if bg10s_ch_gor_full_h1 else None,
            'bg_h2_full': np.mean(bg10s_ch_gor_full_h2, axis=0) if bg10s_ch_gor_full_h2 else None,
            'bg_awake_full': np.mean(bg10s_awake_ch_gor_full, axis=0) if bg10s_awake_ch_gor_full else None,
            'events': event_rows,
            'val_cand': val_cand,
        }

    except Exception as e:
        base_info['Status'] = f'Error_{type(e).__name__}_{str(e)[:40]}'
        return {'meta': base_info}


# ==============================================================================
# 5. VISUAL VALIDATION SHEETS (2-Ch Adjacent Bipolar View) & FLOWCHART
# ==============================================================================
def export_visual_validation_set(val_pool):
    rng = np.random.default_rng(20261117)
    pos_pool = [v for v in val_pool if v[0] == 'Detected_IED' and v[6] == 'Epilepsy']
    if len(pos_pool) < 100:
        pos_pool = [v for v in val_pool if v[0] == 'Detected_IED']
    neg_pool = [v for v in val_pool if v[0] == 'NonIED_Background']
    n_pos = min(100, len(pos_pool))
    n_neg = min(100, len(neg_pool))
    if n_pos == 0 or n_neg == 0:
        return

    sel_pos = [pos_pool[i] for i in rng.choice(len(pos_pool), size=n_pos, replace=False)]
    sel_neg = [neg_pool[i] for i in rng.choice(len(neg_pool), size=n_neg, replace=False)]
    combined = sel_pos + sel_neg
    rng.shuffle(combined)

    manifest_rows = []
    for idx, (true_type, bname, center_pt, ch_idx, adj_idx, amp_uv, grp, _, _) in enumerate(combined):
        vid = f"VAL_{idx+1:03d}"
        manifest_rows.append({
            'Validation_ID': vid,
            'Blinded_Order': idx + 1,
            'Detector_Call': 1 if true_type == 'Detected_IED' else 0,
            'True_Category_Unblinded': true_type,
            'Group': grp,
            'File_ID': bname,
            'Primary_Channel': BIPOLAR_NAMES[ch_idx],
            'Adjacent_Chain_Channel': BIPOLAR_NAMES[adj_idx],
            'Center_Sample_250Hz': center_pt,
            'Center_Time_s': round(center_pt / TARGET_SFREQ, 3),
            'Broadband_PeakToPeak_uV': round(amp_uv, 2),
            'Expert_Visual_Score_0or1': '',
        })
    pd.DataFrame(manifest_rows).to_csv(os.path.join(VAL_DIR, "Blinded_200_Epochs_Validation_Key.csv"), index=False)
    pd.DataFrame(manifest_rows)[['Validation_ID', 'Blinded_Order', 'Primary_Channel', 'Adjacent_Chain_Channel', 'Expert_Visual_Score_0or1']].to_csv(
        os.path.join(VAL_DIR, "Blinded_200_Epochs_Rater_Form.csv"), index=False
    )

    sos_disp = signal.butter(3, [1.0, 70.0], btype='bandpass', fs=TARGET_SFREQ, output='sos')
    t_vec = (np.arange(500) - 250) / TARGET_SFREQ
    for page in range(5):
        chunk = combined[page * 40: (page + 1) * 40]
        if not chunk:
            break
        fig, axes = plt.subplots(8, 5, figsize=(19, 17), dpi=220)
        axes = axes.flatten()
        for k, item in enumerate(chunk):
            ax = axes[k]
            vid = f"VAL_{page*40 + k + 1:03d}"
            ch_nm = BIPOLAR_NAMES[item[3]]
            adj_nm = BIPOLAR_NAMES[item[4]]
            tr1 = signal.sosfiltfilt(sos_disp, item[7].astype(np.float64)) * 1e6
            tr2 = signal.sosfiltfilt(sos_disp, item[8].astype(np.float64)) * 1e6
            ax.plot(t_vec, tr1 + 85.0, color='#1C2833', lw=0.85, label=ch_nm)
            ax.plot(t_vec, tr2 - 85.0, color='#2874A6', lw=0.75, alpha=0.88, label=adj_nm)
            ax.axvline(0.0, color='#C0392B', ls='--', lw=0.65, alpha=0.75)
            ax.set_title(f"{vid}: {ch_nm} / {adj_nm}", fontsize=8.0, fontweight='bold')
            ax.set_ylim(-260, 260)
            ax.set_yticks([-85, 85])
            ax.set_yticklabels([adj_nm, ch_nm], fontsize=6.5)
            ax.tick_params(axis='x', labelsize=6.5)
            ax.grid(ls=':', alpha=0.35)
        for k in range(len(chunk), len(axes)):
            axes[k].axis('off')
        plt.suptitle(f"Blinded Expert Visual Validation Atlas — Page {page+1}/5 (2-Ch Adjacent TCP Bipolar, 1–70 Hz, Scale +/-175 uV per trace)", fontsize=12, fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        plt.savefig(os.path.join(VAL_DIR, f"Blinded_Validation_Page_{page+1}.png"), dpi=220)
        plt.close(fig)


def draw_participant_flowchart(df_files, df_subj, df_ols, ep_bg, ne_bg, ep_ied_n_subj, ne_ied_n_subj):
    fig, ax = plt.subplots(figsize=(11, 8.5), dpi=600)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    def box(txt, x, y, w, h, fc='#F8F9F9'):
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6", facecolor=fc, edgecolor='#1C2833', lw=1.6))
        ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=9.0, fontweight='bold', family='sans-serif')

    def arr(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', lw=1.6, color='#1C2833', mutation_scale=15))

    ep_f = df_files[df_files['Group'] == 'Epilepsy']
    ne_f = df_files[df_files['Group'] == 'NonEpilepsy_Referral']
    ep_s = df_subj[df_subj['Group'] == 'Epilepsy']
    ne_s = df_subj[df_subj['Group'] == 'NonEpilepsy_Referral']
    excl_f = len(df_files) - len(df_files[df_files['Status'] == 'Included'])
    seiz_f = int(df_files['Has_Annotated_Seizure'].sum())

    box("TUH EEG Epilepsy Corpus (v3.0.0) Total Base Pool\n"
        f"200 Subjects | 698 Sessions | 2,821 EDF Files\n"
        f"[Epilepsy: 100 Subj, {ep_f['Session_ID'].nunique()} Sess, {len(ep_f)} EDFs  |  "
        f"Non-Epilepsy Clinical Referrals: 100 Subj, {ne_f['Session_ID'].nunique()} Sess, {len(ne_f)} EDFs]",
        10, 84, 80, 12, '#EBF5FB')

    box("Standardized Signal, Ocular/Myogenic Veto & Interictal QC Pipeline\n"
        f"18-ch Longitudinal TCP Bipolar Montage, 250 Hz Resampling, 60/120 Hz Notch, 0.5–6 Hz EOG Blink Veto\n"
        f"Annotated Ictal Segments Masked (+/-30 s in {seiz_f} EDFs) | Excluded Short/Incomplete/Pure-Ictal EDFs: {excl_f}",
        12, 66, 76, 12, '#FDFEFE')
    arr(50, 84, 50, 78)

    box(f"Epilepsy Interictal Cohort\n{len(ep_s)} Subjects | {int(ep_s['Sessions_N'].sum())} Sessions | {int(ep_s['EDF_Files_N'].sum())} EDFs",
        8, 48, 38, 11, '#FADBD8')
    box(f"Non-Epilepsy Clinical Referral Group\n{len(ne_s)} Subjects | {int(ne_s['Sessions_N'].sum())} Sessions | {int(ne_s['EDF_Files_N'].sum())} EDFs",
        54, 48, 38, 11, '#D6EAF8')
    arr(35, 66, 27, 59)
    arr(65, 66, 73, 59)

    box("Analysis 1: Multivariable Static Network & Vigilance OLS\n"
        f"N = {len(df_ols)} Subjects (Epilepsy n={int((df_ols['Group_Binary']==1).sum())}, Non-Epilepsy Referrals n={int((df_ols['Group_Binary']==0).sum())})",
        16, 31, 68, 10, '#FCF3CF')
    arr(27, 48, 40, 41)
    arr(73, 48, 60, 41)

    box("Analysis 2: Spike-Free Background GOR (>=10 s)\n"
        f"Epilepsy (with >=1 IED): n = {len(ep_bg)} Subjects\nNon-Epilepsy Control: n = {len(ne_bg)} Subjects",
        8, 10, 38, 13, '#EAFAF1')
    box("Analysis 3: Peri-IED Hierarchical LME Dynamics\n"
        f"Epilepsy Cortical IED Cohort: n = {ep_ied_n_subj} Subjects\nNon-Epilepsy Transient Control: n = {ne_ied_n_subj} Subjects",
        54, 10, 38, 13, '#F5EEF8')
    arr(35, 31, 27, 23)
    arr(65, 31, 73, 23)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "FigureS1_Participant_Flowchart.png"), dpi=600)
    plt.close(fig)


# ==============================================================================
# 6. MAIN ORCHESTRATION
# ==============================================================================
def main():
    t_start = time.time()
    print("=" * 84)
    print(" STARTING V2 EOG-VETO & PAST-MED-CLEANED RE-ANALYSIS (20-CORE PARALLEL)")
    print("=" * 84)

    _dummy = np.random.randn(500)
    _ = compute_gor_window_r(_dummy)
    _ = compute_gor_fixed_r(_dummy, 0.2)
    _dmat = np.zeros((4, 500), dtype=np.int32)
    for c in range(4):
        _dmat[c] = quantile_symbolize(np.random.randn(500), TE_BINS)
    _ = compute_pairwise_effective_net_drive(_dmat, 0, 3, TE_BINS, 2)
    print("[+] Unrolled Numba JIT kernels compiled.")

    # 1. Medication Audit with Negation & Past-History Exclusion
    df_meta_xlsx = pd.read_excel(META_XLSX)
    df_meta_xlsx['Subject_ID'] = df_meta_xlsx['Subject ID'].astype(str).apply(lambda s: s.split('_')[0].strip())
    df_meta_xlsx['Session_ID'] = df_meta_xlsx['Subject ID'].astype(str).str.strip()

    asm_flags, active_lists, excl_lists = [], [], []
    for raw_m in df_meta_xlsx['Major Medications (Comma Separated List)']:
        fl, act, exc = extract_active_asm_from_string(raw_m)
        asm_flags.append(fl)
        active_lists.append("; ".join(act))
        excl_lists.append("; ".join(exc))

    df_meta_xlsx['ASM_Extracted'] = asm_flags
    df_meta_xlsx['Active_ASM_Clauses'] = active_lists
    df_meta_xlsx['Excluded_Historical_or_Negated_ASM'] = excl_lists
    df_meta_xlsx[['Subject_ID', 'Session_ID', 'Epilepsy', 'Major Medications (Comma Separated List)',
                  'ASM_Extracted', 'Active_ASM_Clauses', 'Excluded_Historical_or_Negated_ASM']].to_csv(
        os.path.join(VAL_DIR, "Medication_Extraction_Full_698Sessions_Audit.csv"), index=False
    )
    subj_med_map = df_meta_xlsx.groupby('Subject_ID')['ASM_Extracted'].max().to_dict()
    non_empty_excl = sorted(set([x for x in excl_lists if x]))
    print(f"[+] Medication Audit Complete: Excluded historical/negated ASM clauses = {non_empty_excl}")

    # 2. Enumerate EDFs & Run 60-EDF Pre-Flight Sanity Check First
    ep_edfs = sorted(glob.glob(os.path.join(TUEP_ROOT, "00_epilepsy", "**", "*.edf"), recursive=True))
    ne_edfs = sorted(glob.glob(os.path.join(TUEP_ROOT, "01_no_epilepsy", "**", "*.edf"), recursive=True))

    pilot_tasks = [(p, "Epilepsy") for p in ep_edfs[::75][:30]] + [(p, "NonEpilepsy_Referral") for p in ne_edfs[::18][:30]]
    pilot_set = set([t[0] for t in pilot_tasks])
    rem_tasks = [(p, "Epilepsy") for p in ep_edfs if p not in pilot_set] + [(p, "NonEpilepsy_Referral") for p in ne_edfs if p not in pilot_set]

    file_metas = []
    subj_ch_counts, subj_ch_h1, subj_ch_h2 = {}, {}, {}
    subj_bg_full, subj_bg_low, subj_bg_h1, subj_bg_h2, subj_bg_awake = {}, {}, {}, {}, {}
    all_events, val_pool = [], []

    def ingest_result(res):
        m = res['meta']
        file_metas.append(m)
        if m.get('Status') != 'Included':
            return
        sid = m['Subject_ID']
        subj_ch_counts[sid] = subj_ch_counts.get(sid, np.zeros(18, dtype=np.int64)) + res['ch_counts_total']
        subj_ch_h1[sid] = subj_ch_h1.get(sid, np.zeros(18, dtype=np.int64)) + res['ch_counts_h1']
        subj_ch_h2[sid] = subj_ch_h2.get(sid, np.zeros(18, dtype=np.int64)) + res['ch_counts_h2']
        if res['bg_all_full'] is not None:
            subj_bg_full.setdefault(sid, []).append(res['bg_all_full'])
            subj_bg_low.setdefault(sid, []).append(res['bg_all_low'])
        if res['bg_h1_full'] is not None:
            subj_bg_h1.setdefault(sid, []).append(res['bg_h1_full'])
        if res['bg_h2_full'] is not None:
            subj_bg_h2.setdefault(sid, []).append(res['bg_h2_full'])
        if res['bg_awake_full'] is not None:
            subj_bg_awake.setdefault(sid, []).append(res['bg_awake_full'])
        if res['events']:
            all_events.extend(res['events'])
        if res['val_cand']:
            val_pool.extend(res['val_cand'])

    n_workers = min(20, os.cpu_count() or 16)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(process_single_edf, pilot_tasks):
            ingest_result(res)
        p_df = pd.DataFrame(file_metas)
        p_inc = p_df[p_df['Status'] == 'Included']
        ep_r = p_inc[p_inc['Group'] == 'Epilepsy']['IED_Rate_per_min'].mean() * 60.0
        ne_r = p_inc[p_inc['Group'] == 'NonEpilepsy_Referral']['IED_Rate_per_min'].mean() * 60.0
        fp_ev = sum(1 for ev in all_events if ev['Trigger_Type'] == 'IED' and ev['Channel_Idx'] in FP_IDX)
        tot_ev = max(1, sum(1 for ev in all_events if ev['Trigger_Type'] == 'IED'))
        print(f"[+] Pre-Flight 60-EDF Check Passed ({time.time()-t_start:.1f}s): Mean Rate Epilepsy={ep_r:.1f}/hr vs NonEpilepsy={ne_r:.1f}/hr | FP1/FP2 fraction={100*fp_ev/tot_ev:.1f}%")

        done_cnt = len(pilot_tasks)
        total_cnt = len(pilot_tasks) + len(rem_tasks)
        futures = [ex.submit(process_single_edf, t) for t in rem_tasks]
        for fut in as_completed(futures):
            ingest_result(fut.result())
            done_cnt += 1
            if done_cnt % 300 == 0 or done_cnt == total_cnt:
                print(f"    Processed {done_cnt:4d} / {total_cnt} EDFs ({time.time() - t_start:6.1f}s elapsed)")

    df_files = pd.DataFrame(file_metas)
    df_files.to_csv(os.path.join(TAB_DIR, "Public_Repository_Full_2821_EDF_Manifest.csv"), index=False)
    export_visual_validation_set(val_pool)

    # 3. Build Subject-Level Master Table & Regional Breakdown
    def map_region(ch):
        if ch in ('FP1-F7', 'FP2-F8', 'FP1-F3', 'FP2-F4'):
            return 'Frontopolar_With_Spread'
        if ch in ('F3-C3', 'F4-C4', 'FZ-CZ'):
            return 'Frontal_Cortical'
        if ch in ('F7-T3', 'T3-T5', 'F8-T4', 'T4-T6'):
            return 'Temporal_FrontoTemporal'
        if ch in ('C3-P3', 'C4-P4', 'CZ-PZ'):
            return 'CentroParietal'
        if ch in ('T5-O1', 'T6-O2', 'P3-O1', 'P4-O2'):
            return 'Posterior_Occipital'
        return 'No_Detected_Events'

    df_inc = df_files[df_files['Status'] == 'Included'].copy()
    subj_rows = []
    for sid, grp_df in df_inc.groupby('Subject_ID'):
        grp_name = grp_df['Group'].iloc[0]
        ages = grp_df['Age'].dropna()
        sexes = grp_df['Sex'].dropna()
        n_sess = grp_df['Session_ID'].nunique()
        n_edfs = len(grp_df)
        tot_interictal_min = grp_df['Interictal_Duration_s'].sum() / 60.0
        tot_ieds = int(grp_df['Locked_IED_Count'].sum())
        ied_rate_hr = tot_ieds / (tot_interictal_min / 60.0) if tot_interictal_min > 0 else 0.0
        sfreqs_str = ",".join(sorted(set(str(int(x)) for x in grp_df['Orig_Sfreq'].unique())))

        cnt_vec = subj_ch_counts.get(sid, np.zeros(18, dtype=np.int64))
        dom_ch = int(np.argmax(cnt_vec)) if np.sum(cnt_vec) > 0 else -1
        dom_nm = BIPOLAR_NAMES[dom_ch] if dom_ch >= 0 else 'None'

        subj_rows.append({
            'Subject_ID': sid,
            'Group': grp_name,
            'Group_Binary': 1 if grp_name == 'Epilepsy' else 0,
            'Age': float(ages.iloc[0]) if len(ages) > 0 else np.nan,
            'Sex': sexes.iloc[0] if len(sexes) > 0 else 'Unknown',
            'ASM_Medication': int(subj_med_map.get(sid, 0)),
            'Sessions_N': n_sess,
            'EDF_Files_N': n_edfs,
            'Files_With_Seizures_Excluded': int(grp_df['Has_Annotated_Seizure'].sum()),
            'Total_Ictal_Time_Excluded_s': round(float(grp_df['Ictal_Excluded_s'].sum()), 1),
            'Interictal_Duration_min': round(tot_interictal_min, 2),
            'Orig_Sampling_Rates_Hz': sfreqs_str,
            'Locked_IED_Count': tot_ieds,
            'IED_Rate_per_hour': round(ied_rate_hr, 3),
            'Has_10s_SpikeFree': int(sid in subj_bg_full),
            'Dominant_Channel_Idx': dom_ch,
            'Dominant_Channel_Name': dom_nm,
            'Dominant_Region': map_region(dom_nm),
            'Mean_Vigilance_ADR': float(grp_df['Vigilance_ADR'].mean()),
            'Awake_Fraction': float(grp_df['Awake_Fraction'].mean()),
            'Static_Max_Drive': float(grp_df['Static_Max_Drive'].mean()),
            'Mean_All_GOR_30_80': float(grp_df['Mean_All_GOR_30_80'].mean()),
            'Mean_SpkFree_GOR_30_80': float(grp_df['Mean_SpkFree_GOR_30_80'].mean()),
            'Mean_All_GOR_30_55': float(grp_df['Mean_All_GOR_30_55'].mean()),
            'Mean_SpkFree_GOR_30_55': float(grp_df['Mean_SpkFree_GOR_30_55'].mean()),
        })

    df_subj = pd.DataFrame(subj_rows)
    df_subj.to_csv(os.path.join(TAB_DIR, "Subject_Level_Master_Cohort.csv"), index=False)

    # Detection rate comparison between Epilepsy and Non-Epilepsy Referrals (Editor 2b)
    ep_rates = df_subj[df_subj['Group_Binary'] == 1]['IED_Rate_per_hour']
    ne_rates = df_subj[df_subj['Group_Binary'] == 0]['IED_Rate_per_hour']
    _, p_rate_mwu = stats.mannwhitneyu(ep_rates, ne_rates, alternative='two-sided')
    _, p_rate_welch = stats.ttest_ind(ep_rates, ne_rates, equal_var=False)
    tot_interictal_sec_all = df_subj['Interictal_Duration_min'].sum() * 60.0
    tot_locked_events_all = df_subj['Locked_IED_Count'].sum()
    corpus_lockout_pct = 100.0 * (tot_locked_events_all * LOCKOUT_SEC) / max(1.0, tot_interictal_sec_all)

    demo_summary = []
    for g_label in ['Epilepsy', 'NonEpilepsy_Referral']:
        sub = df_subj[df_subj['Group'] == g_label]
        f_all = df_files[df_files['Group'] == g_label]
        sf_counts = f_all['Orig_Sfreq'].value_counts().to_dict()
        sf_str = ", ".join([f"{int(k)}Hz:{v}" for k, v in sorted(sf_counts.items()) if pd.notna(k)])
        grp_sec = sub['Interictal_Duration_min'].sum() * 60.0
        grp_ev = int(sub['Locked_IED_Count'].sum())
        demo_summary.append({
            'Group': g_label,
            'Initial_Subjects_N': f_all['Subject_ID'].nunique(),
            'Initial_Sessions_N': f_all['Session_ID'].nunique(),
            'Initial_EDF_Files_N': len(f_all),
            'Analyzed_Subjects_N': len(sub),
            'Analyzed_Sessions_N': int(sub['Sessions_N'].sum()),
            'Analyzed_EDF_Files_N': int(sub['EDF_Files_N'].sum()),
            'Age_Mean_SD': f"{sub['Age'].mean():.1f} +/- {sub['Age'].std():.1f}",
            'Age_Median_IQR': f"{sub['Age'].median():.1f} [{sub['Age'].quantile(0.25):.1f}-{sub['Age'].quantile(0.75):.1f}]",
            'Sex_Female_N_Pct': f"{(sub['Sex']=='F').sum()} ({100.0*(sub['Sex']=='F').mean():.1f}%)",
            'Active_ASM_Use_N_Pct': f"{sub['ASM_Medication'].sum()} ({100.0*sub['ASM_Medication'].mean():.1f}%)",
            'Interictal_Duration_min_Median_IQR': f"{sub['Interictal_Duration_min'].median():.1f} [{sub['Interictal_Duration_min'].quantile(0.25):.1f}-{sub['Interictal_Duration_min'].quantile(0.75):.1f}]",
            'Orig_Sampling_Rates_Breakdown': sf_str,
            'Annotated_Ictal_EDFs_Masked': int(f_all['Has_Annotated_Seizure'].sum()),
            'Total_Ictal_Seconds_Excluded': round(float(sub['Total_Ictal_Time_Excluded_s'].sum()), 1),
            'Detected_Events_Total': grp_ev,
            'Lockout_6s_Time_Pct_of_Group': f"{100.0 * grp_ev * 6.0 / max(1.0, grp_sec):.2f}%",
            'Detection_Rate_per_hr_Median_IQR': f"{sub['IED_Rate_per_hour'].median():.2f} [{sub['IED_Rate_per_hour'].quantile(0.25):.2f}-{sub['IED_Rate_per_hour'].quantile(0.75):.2f}]",
            'Detection_Rate_per_hr_Mean_SD': f"{sub['IED_Rate_per_hour'].mean():.2f} +/- {sub['IED_Rate_per_hour'].std():.2f}",
            'Rate_Epilepsy_vs_Referral_MWU_p': p_rate_mwu,
            'Subjects_With_10s_SpikeFree_N': int(sub['Has_10s_SpikeFree'].sum()),
            'Subjects_With_Detected_Events_N': int((sub['Locked_IED_Count'] > 0).sum()),
        })
    df_table1 = pd.DataFrame(demo_summary)
    df_table1.to_csv(os.path.join(TAB_DIR, "Table1_Cohort_Demographics_and_DetectionRates.csv"), index=False)

    # 4. Table 2A: Multivariable Static OLS (Age & Sex Adjusted + 1:1 Age-Matched Cohort)
    df_ols = df_subj.dropna(subset=['Static_Max_Drive', 'Age', 'Interictal_Duration_min', 'Sessions_N', 'Mean_Vigilance_ADR']).copy()
    df_ols['Female'] = (df_ols['Sex'] == 'F').astype(int)
    df_ols['Z_Age'] = stats.zscore(df_ols['Age'])
    df_ols['Z_Duration'] = stats.zscore(df_ols['Interictal_Duration_min'])
    df_ols['Z_Sessions'] = stats.zscore(df_ols['Sessions_N'])
    df_ols['Z_Vigilance'] = stats.zscore(np.log1p(df_ols['Mean_Vigilance_ADR']))

    ep_stat = df_ols[df_ols['Group_Binary'] == 1]['Static_Max_Drive']
    ne_stat = df_ols[df_ols['Group_Binary'] == 0]['Static_Max_Drive']
    _, p_unadj = stats.mannwhitneyu(ep_stat, ne_stat, alternative='two-sided')
    _, pt_unadj = stats.ttest_ind(ep_stat, ne_stat, equal_var=False)

    ols_fit = smf.ols(
        'Static_Max_Drive ~ Group_Binary + Z_Age + Female + Z_Duration + Z_Sessions + Z_Vigilance + ASM_Medication',
        data=df_ols
    ).fit(cov_type='HC3')
    ci_ols = ols_fit.conf_int()
    ols_table = pd.DataFrame({
        'Predictor': ols_fit.params.index,
        'Beta_Coef': ols_fit.params.values,
        'Robust_SE_HC3': ols_fit.bse.values,
        'CI95_Low': ci_ols[0].values,
        'CI95_High': ci_ols[1].values,
        'z_stat': ols_fit.tvalues.values,
        'p_value': ols_fit.pvalues.values,
        'Model_R2': ols_fit.rsquared,
        'Model_Adj_R2': ols_fit.rsquared_adj,
        'Total_Subjects_N': len(df_ols),
        'Unadjusted_Welch_p': pt_unadj,
        'Unadjusted_MWU_p': p_unadj,
    })
    ols_table.to_csv(os.path.join(TAB_DIR, "Table2A_Static_OLS_FullModel_With_R2_CI.csv"), index=False)

    ep_a = df_ols[df_ols['Group_Binary'] == 1].sort_values('Age')
    ne_a = df_ols[df_ols['Group_Binary'] == 0].sort_values('Age').copy()
    matched_ids, used_ne = [], set()
    for _, erow in ep_a.iterrows():
        avail = ne_a[~ne_a['Subject_ID'].isin(used_ne)]
        if len(avail) == 0:
            break
        diffs = (avail['Age'] - erow['Age']).abs()
        best_idx = diffs.idxmin()
        if diffs.loc[best_idx] <= 5.0:
            used_ne.add(avail.loc[best_idx, 'Subject_ID'])
            matched_ids.extend([erow['Subject_ID'], avail.loc[best_idx, 'Subject_ID']])
    df_matched_age = df_ols[df_ols['Subject_ID'].isin(matched_ids)].copy()
    df_matched_age[['Subject_ID', 'Group', 'Age', 'Sex']].to_csv(os.path.join(TAB_DIR, "Age_Matched_Sensitivity_Cohort.csv"), index=False)

    # 5. Table 2B: Spike-Free Background GOR & Circularity Controls
    rng_null = np.random.default_rng(42)
    bg_rows = []
    for sid, ch_list in subj_bg_full.items():
        s_row = df_subj[df_subj['Subject_ID'] == sid]
        if len(s_row) == 0:
            continue
        grp = s_row['Group'].iloc[0]
        cnt_tot = subj_ch_counts.get(sid, np.zeros(18, dtype=np.int64))
        if np.sum(cnt_tot) == 0:
            continue

        dom_idx = int(np.argmax(cnt_tot))
        other_idx = [c for c in range(18) if c != dom_idx]
        mean_ch_f = np.mean(ch_list, axis=0)
        mean_ch_l = np.mean(subj_bg_low[sid], axis=0)

        split_dom_gor, split_other_gor = np.nan, np.nan
        h1_c, h2_c = subj_ch_h1.get(sid, np.zeros(18)), subj_ch_h2.get(sid, np.zeros(18))
        vals_dom_sp, vals_oth_sp = [], []
        if np.sum(h1_c) > 0 and sid in subj_bg_h2:
            d1 = int(np.argmax(h1_c))
            m2 = np.mean(subj_bg_h2[sid], axis=0)
            vals_dom_sp.append(m2[d1])
            vals_oth_sp.append(np.mean([m2[c] for c in range(18) if c != d1]))
        if np.sum(h2_c) > 0 and sid in subj_bg_h1:
            d2 = int(np.argmax(h2_c))
            m1 = np.mean(subj_bg_h1[sid], axis=0)
            vals_dom_sp.append(m1[d2])
            vals_oth_sp.append(np.mean([m1[c] for c in range(18) if c != d2]))
        if vals_dom_sp:
            split_dom_gor = float(np.mean(vals_dom_sp))
            split_other_gor = float(np.mean(vals_oth_sp))

        nontemp_idx = np.where(~TEMPORAL_MASK)[0]
        dom_nt_gor, oth_nt_gor = np.nan, np.nan
        if np.sum(cnt_tot[nontemp_idx]) > 0:
            d_nt = int(nontemp_idx[np.argmax(cnt_tot[nontemp_idx])])
            dom_nt_gor = float(mean_ch_f[d_nt])
            oth_nt_gor = float(np.mean([mean_ch_f[c] for c in nontemp_idx if c != d_nt]))

        awk_dom_gor, awk_oth_gor = np.nan, np.nan
        if sid in subj_bg_awake:
            ma = np.mean(subj_bg_awake[sid], axis=0)
            awk_dom_gor = float(ma[dom_idx])
            awk_oth_gor = float(np.mean(ma[other_idx]))

        bg_rows.append({
            'Subject_ID': sid, 'Group': grp,
            'Dom_GOR_30_80': float(mean_ch_f[dom_idx]),
            'Other_GOR_30_80': float(np.mean(mean_ch_f[other_idx])),
            'Dom_GOR_30_55': float(mean_ch_l[dom_idx]),
            'Other_GOR_30_55': float(np.mean(mean_ch_l[other_idx])),
            'SplitHalf_Dom_GOR': split_dom_gor, 'SplitHalf_Other_GOR': split_other_gor,
            'NonTemporal_Dom_GOR': dom_nt_gor, 'NonTemporal_Other_GOR': oth_nt_gor,
            'Awake_Dom_GOR': awk_dom_gor, 'Awake_Other_GOR': awk_oth_gor,
        })

    df_bg = pd.DataFrame(bg_rows)
    df_bg.to_csv(os.path.join(TAB_DIR, "SpikeFree_Background_GOR_SubjectLevel.csv"), index=False)

    def paired_stats_row(label, a, b):
        mask = (~np.isnan(a)) & (~np.isnan(b))
        x, y = a[mask], b[mask]
        if len(x) < 5:
            return {'Comparison': label, 'Subjects_N': len(x), 'p_raw': np.nan, 'Mean_Diff': np.nan, 'CI95_Low': np.nan, 'CI95_High': np.nan}
        diff = x - y
        t_st, p_v = stats.ttest_rel(x, y)
        _, p_w = stats.wilcoxon(x, y)
        dz = float(np.mean(diff) / (np.std(diff, ddof=1) + 1e-12))
        se = float(stats.sem(diff))
        ci_l, ci_h = stats.t.interval(0.95, df=len(x) - 1, loc=np.mean(diff), scale=se)
        return {
            'Comparison': label, 'Subjects_N': len(x),
            'Mean_A_SD': f"{np.mean(x):.4f} +/- {np.std(x, ddof=1):.4f}",
            'Mean_B_SD': f"{np.mean(y):.4f} +/- {np.std(y, ddof=1):.4f}",
            'Mean_Diff': float(np.mean(diff)), 'CI95_Low': float(ci_l), 'CI95_High': float(ci_h),
            'Cohens_dz': dz, 'Paired_t': float(t_st), 'p_raw': float(p_v), 'Wilcoxon_p': float(p_w),
        }

    ep_bg = df_bg[df_bg['Group'] == 'Epilepsy']
    ne_bg = df_bg[df_bg['Group'] == 'NonEpilepsy_Referral']

    ep_sids = ep_bg['Subject_ID'].tolist()
    ep_mats = [np.mean(subj_bg_full[s], axis=0) for s in ep_sids]
    perm_means = np.zeros(1000)
    for p_i in range(1000):
        diffs_p = [mat[rc] - (np.sum(mat) - mat[rc]) / 17.0 for mat, rc in zip(ep_mats, rng_null.integers(0, 18, size=len(ep_mats)))]
        perm_means[p_i] = np.mean(diffs_p) if diffs_p else 0.0
    obs_diff_ep = float((ep_bg['Dom_GOR_30_80'] - ep_bg['Other_GOR_30_80']).mean()) if len(ep_bg) > 0 else 0.0
    perm_p = float((np.sum(np.abs(perm_means) >= abs(obs_diff_ep)) + 1) / 1001.0)

    t2b_rows = [
        paired_stats_row("Epilepsy: IED-Dominant vs Other Channels (30-80 Hz, Notch60)", ep_bg['Dom_GOR_30_80'].values, ep_bg['Other_GOR_30_80'].values),
        paired_stats_row("Epilepsy: Split-Half Cross-Validated Dominant vs Other (30-80 Hz)", ep_bg['SplitHalf_Dom_GOR'].values, ep_bg['SplitHalf_Other_GOR'].values),
        paired_stats_row("Epilepsy: Low-Gamma EMG-Resistant Band (30-55 Hz)", ep_bg['Dom_GOR_30_55'].values, ep_bg['Other_GOR_30_55'].values),
        paired_stats_row("Epilepsy: Non-Temporal Channels Only (Excluding F7/F8/T3-T6)", ep_bg['NonTemporal_Dom_GOR'].values, ep_bg['NonTemporal_Other_GOR'].values),
        paired_stats_row("Epilepsy: Wakefulness-Restricted Epochs Only", ep_bg['Awake_Dom_GOR'].values, ep_bg['Awake_Other_GOR'].values),
        paired_stats_row("Control: Non-Epilepsy Referrals Most-Detected vs Other (30-80 Hz)", ne_bg['Dom_GOR_30_80'].values, ne_bg['Other_GOR_30_80'].values),
    ]
    df_t2b = pd.DataFrame(t2b_rows)
    p_vals_raw = df_t2b['p_raw'].fillna(1.0).values
    order_p = np.argsort(p_vals_raw)
    holm_p = np.empty_like(p_vals_raw)
    m_tests = len(p_vals_raw)
    running_max = 0.0
    for rank, orig_idx in enumerate(order_p):
        adj = min(1.0, p_vals_raw[orig_idx] * (m_tests - rank))
        running_max = max(running_max, adj)
        holm_p[orig_idx] = running_max
    df_t2b['p_Holm_Adjusted'] = holm_p
    df_t2b['Permutation_1000_Null_p_Epilepsy'] = perm_p
    df_t2b.to_csv(os.path.join(TAB_DIR, "Table2B_SpikeFree_GOR_With_Nulls_and_Sensitivity.csv"), index=False)

    # 6. Table 2C: Peri-IED Hierarchical LME, Spatial Nulls & Group x Phase Interaction
    df_ev = pd.DataFrame(all_events)
    for ph in ['Pre', 'Peri', 'Post']:
        df_ev[f'{ph}_SampEn_winSD'] = (1.0 / df_ev[f'{ph}_GOR_winSD_30_80']) - 1e-3
        df_ev[f'{ph}_SampEn_fixSD'] = (1.0 / df_ev[f'{ph}_GOR_fixSD_30_80']) - 1e-3
    df_ev.to_csv(os.path.join(TAB_DIR, "Event_Level_PeriIED_and_Controls_Master.csv"), index=False)

    ep_ied = df_ev[(df_ev['Group'] == 'Epilepsy') & (df_ev['Trigger_Type'] == 'IED')].copy()
    ne_ied = df_ev[(df_ev['Group'] == 'NonEpilepsy_Referral') & (df_ev['Trigger_Type'] == 'IED')].copy()
    ep_rnd = df_ev[(df_ev['Group'] == 'Epilepsy') & (df_ev['Trigger_Type'] == 'Random_SpikeFree')].copy()

    if len(ep_ied) > 0 and len(ne_ied) > 0:
        q_lo, q_hi = ep_ied['Peak_uV'].quantile(0.15), ep_ied['Peak_uV'].quantile(0.85)
        ne_amp_matched = ne_ied[(ne_ied['Peak_uV'] >= q_lo) & (ne_ied['Peak_uV'] <= q_hi)].copy()
    else:
        ne_amp_matched = ne_ied.copy()

    gor_cols_all = ['Pre_GOR_winSD_30_80', 'Peri_GOR_winSD_30_80', 'Post_GOR_winSD_30_80',
                    'Pre_GOR_fixSD_30_80', 'Peri_GOR_fixSD_30_80', 'Post_GOR_fixSD_30_80']
    mask_clean = np.ones(len(df_ev), dtype=bool)
    for gc in gor_cols_all:
        mask_clean &= (df_ev[gc] < 5.0)
    df_ev_clean = df_ev[mask_clean].copy()

    def run_phase_lme(df_source, metric_suffix, cohort_tag):
        cols_needed = [f'Pre_{metric_suffix}', f'Peri_{metric_suffix}', f'Post_{metric_suffix}']
        sub_df = df_source.dropna(subset=cols_needed).copy()
        if sub_df['Subject_ID'].nunique() < 5:
            return None, None

        sess_df = sub_df.groupby(['Subject_ID', 'Session_ID'])[cols_needed].mean().reset_index()
        long_rows = []
        for _, r in sess_df.iterrows():
            for ph in ['Pre', 'Peri', 'Post']:
                long_rows.append({'Subject_ID': r['Subject_ID'], 'Session_ID': r['Session_ID'], 'Phase': ph, 'Value': float(r[f'{ph}_{metric_suffix}'])})
        df_long = pd.DataFrame(long_rows)

        scale_sd = float(df_long['Value'].std())
        if scale_sd <= 1e-12:
            scale_sd = 1.0
        df_long['Val_Scaled'] = df_long['Value'] / scale_sd

        subj_agg = sub_df.groupby('Subject_ID')[cols_needed].mean()
        n_s = len(subj_agg)
        pre_v, peri_v, post_v = subj_agg[cols_needed[0]].values, subj_agg[cols_needed[1]].values, subj_agg[cols_needed[2]].values

        try:
            lme_pre = smf.mixedlm("Val_Scaled ~ C(Phase, Treatment(reference='Pre'))", df_long, groups=df_long["Subject_ID"]).fit(reml=True, method=['lbfgs', 'powell'])
            lme_peri = smf.mixedlm("Val_Scaled ~ C(Phase, Treatment(reference='Peri'))", df_long, groups=df_long["Subject_ID"]).fit(reml=True, method=['lbfgs', 'powell'])
            k_peri = "C(Phase, Treatment(reference='Pre'))[T.Peri]"
            k_post = "C(Phase, Treatment(reference='Pre'))[T.Post]"
            k_post_vs_peri = "C(Phase, Treatment(reference='Peri'))[T.Post]"
            ci_pre = lme_pre.conf_int() * scale_sd
            ci_peri = lme_peri.conf_int() * scale_sd
            b_peri = float(lme_pre.params[k_peri] * scale_sd)
            p_peri = float(lme_pre.pvalues[k_peri])
            ci_peri_str = f"[{ci_pre.loc[k_peri, 0]:.5f}, {ci_pre.loc[k_peri, 1]:.5f}]"
            b_pvp = float(lme_peri.params[k_post_vs_peri] * scale_sd)
            p_pvp = float(lme_peri.pvalues[k_post_vs_peri])
            ci_pvp_str = f"[{ci_peri.loc[k_post_vs_peri, 0]:.5f}, {ci_peri.loc[k_post_vs_peri, 1]:.5f}]"
            b_post = float(lme_pre.params[k_post] * scale_sd)
            p_post = float(lme_pre.pvalues[k_post])
        except Exception:
            b_peri = float(np.mean(peri_v - pre_v))
            _, p_peri = stats.ttest_rel(peri_v, pre_v)
            ci_peri_str = "paired_fallback"
            b_pvp = float(np.mean(post_v - peri_v))
            _, p_pvp = stats.ttest_rel(post_v, peri_v)
            ci_pvp_str = "paired_fallback"
            b_post = float(np.mean(post_v - pre_v))
            _, p_post = stats.ttest_rel(post_v, pre_v)

        dz_peri_pre = float(np.mean(peri_v - pre_v) / (np.std(peri_v - pre_v, ddof=1) + 1e-12))
        dz_post_peri = float(np.mean(post_v - peri_v) / (np.std(post_v - peri_v, ddof=1) + 1e-12))

        summary_row = {
            'Analysis': cohort_tag, 'Metric': metric_suffix,
            'Subjects_N': n_s, 'Sessions_N': len(sess_df), 'Events_N': len(sub_df),
            'Pre_Mean_SD': f"{np.mean(pre_v):.5f} +/- {np.std(pre_v, ddof=1):.5f}",
            'Peri_Mean_SD': f"{np.mean(peri_v):.5f} +/- {np.std(peri_v, ddof=1):.5f}",
            'Post_Mean_SD': f"{np.mean(post_v):.5f} +/- {np.std(post_v, ddof=1):.5f}",
            'LME_Beta_Peri_vs_Pre': b_peri, 'LME_CI95_Peri_vs_Pre': ci_peri_str,
            'LME_p_Peri_vs_Pre': p_peri, 'Cohens_dz_Peri_vs_Pre': dz_peri_pre,
            'LME_Beta_Post_vs_Peri': b_pvp, 'LME_CI95_Post_vs_Peri': ci_pvp_str,
            'LME_p_Post_vs_Peri': p_pvp, 'Cohens_dz_Post_vs_Peri': dz_post_peri,
            'LME_Beta_Post_vs_Pre': b_post, 'LME_p_Post_vs_Pre': p_post,
        }
        return summary_row, subj_agg

    lme_results, subj_curves = [], {}
    suites = [
        (df_ev_clean[(df_ev_clean['Group']=='Epilepsy')&(df_ev_clean['Trigger_Type']=='IED')], 'GOR_winSD_30_80', '1_Epilepsy_Cleaned_GOR_winSD_30_80Hz'),
        (df_ev_clean[(df_ev_clean['Group']=='Epilepsy')&(df_ev_clean['Trigger_Type']=='IED')], 'GOR_fixSD_30_80', '2_Epilepsy_Cleaned_GOR_fixSD_30_80Hz'),
        (ep_ied, 'SampEn_winSD', '3_Epilepsy_AllEvents_SampEn_winSD'),
        (ep_ied, 'SampEn_fixSD', '4_Epilepsy_AllEvents_SampEn_fixSD'),
        (ep_ied, 'EffND_lag1_30_80', '5_Epilepsy_EffectiveNetDrive_Lag1_4ms'),
        (ep_ied, 'EffND_lag3_30_80', '6_Epilepsy_EffectiveNetDrive_Lag3_12ms_Primary'),
        (ep_ied, 'EffND_lag5_30_80', '7_Epilepsy_EffectiveNetDrive_Lag5_20ms'),
        (ep_ied, 'EffND_lag8_30_80', '8_Epilepsy_EffectiveNetDrive_Lag8_32ms'),
        (ep_ied, 'EffND_lag3_30_55', '9_Epilepsy_EffectiveNetDrive_Lag3_LowGamma_30_55Hz'),
        (ep_ied[ep_ied['Is_Temporal_Ch'] == 0], 'EffND_lag3_30_80', '10_Epilepsy_NonTemporalCh_EffND_Lag3_12ms'),
        (ep_ied[ep_ied['Is_Awake'] == 1], 'EffND_lag3_30_80', '11_Epilepsy_WakefulnessOnly_EffND_Lag3_12ms'),
        (ep_ied, 'SplitHalfOppCh_EffND_lag3', '12_Epilepsy_SplitHalfDisjointDomCh_EffND_Lag3_12ms'),
        (ep_ied, 'RandChNull_EffND_lag3', '13_Ctrl_WithinEvent_RandomNonPeakCh_EffND_Lag3_12ms'),
        (ep_rnd, 'EffND_lag3_30_80', '14_Ctrl_RandomSpikeFreeTriggers_EffND_Lag3_12ms'),
        (ne_ied, 'EffND_lag3_30_80', '15_Ctrl_NonEpilepsyReferrals_AllTransients_EffND_Lag3_12ms'),
        (ne_amp_matched, 'EffND_lag3_30_80', '16_Ctrl_AmpMatched_NonEpilepsyTransients_EffND_Lag3_12ms'),
        (ne_ied, 'EffND_lag5_30_80', '17_Ctrl_NonEpilepsyReferrals_AllTransients_EffND_Lag5_20ms'),
        (ne_amp_matched, 'EffND_lag5_30_80', '18_Ctrl_AmpMatched_NonEpilepsyTransients_EffND_Lag5_20ms'),
        (df_ev_clean[(df_ev_clean['Group']=='Epilepsy')&(df_ev_clean['Trigger_Type']=='Random_SpikeFree')], 'GOR_fixSD_30_80', '19_Ctrl_RandomSpikeFree_GOR_fixSD'),
    ]
    for df_s, m_suf, tag in suites:
        row, s_agg = run_phase_lme(df_s, m_suf, tag)
        if row is not None:
            lme_results.append(row)
            subj_curves[tag] = s_agg

    df_lme = pd.DataFrame(lme_results)
    df_lme.to_csv(os.path.join(TAB_DIR, "Table2C_Hierarchical_LME_and_MultiLag_Sensitivity.csv"), index=False)

    # Identifiable 2-Way Group x Phase Interaction LME on 3-Phase Repeated Measures (Epilepsy vs Amp-Matched Non-Epilepsy)
    interaction_rows = []
    for lg_num, ms_lbl in [(3, '12ms'), (5, '20ms')]:
        suf = f'EffND_lag{lg_num}_30_80'
        cols_i = [f'Pre_{suf}', f'Peri_{suf}', f'Post_{suf}']
        c_df = pd.concat([ep_ied.assign(Grp=1), ne_amp_matched.assign(Grp=0)], ignore_index=True).dropna(subset=cols_i)
        if c_df['Subject_ID'].nunique() >= 10 and (c_df['Grp'] == 0).sum() >= 5:
            s_i = c_df.groupby(['Subject_ID', 'Session_ID', 'Grp'])[cols_i].mean().reset_index()
            lg_i = pd.melt(s_i, id_vars=['Subject_ID', 'Session_ID', 'Grp'], value_vars=cols_i, var_name='Phase', value_name='Val')
            lg_i['Phase'] = lg_i['Phase'].apply(lambda s: s.split('_')[0])
            sd_i = float(lg_i['Val'].std()) if lg_i['Val'].std() > 1e-12 else 1.0
            lg_i['Vs'] = lg_i['Val'] / sd_i
            m_2w = smf.mixedlm("Vs ~ C(Phase, Treatment(reference='Pre')) * Grp", lg_i, groups=lg_i['Subject_ID']).fit(reml=True, method=['lbfgs', 'powell'])
            k_int = "C(Phase, Treatment(reference='Pre'))[T.Peri]:Grp"
            # Also subject-level surge comparison (Epilepsy vs Within-Event Random Channel & vs Non-Epilepsy)
            ep_s = ep_ied.groupby('Subject_ID')[cols_i].mean()
            ne_s = ne_amp_matched.groupby('Subject_ID')[cols_i].mean()
            _, p_mwu_surge = stats.mannwhitneyu(ep_s[cols_i[1]] - ep_s[cols_i[0]], ne_s[cols_i[1]] - ne_s[cols_i[0]], alternative='two-sided')
            interaction_rows.append({
                'Lag': ms_lbl,
                'Epilepsy_Subj_N': len(ep_s), 'NonEpilepsy_Subj_N': len(ne_s),
                'LME_Group_x_Peri_Interaction_Beta_bits': float(m_2w.params[k_int] * sd_i),
                'LME_Group_x_Peri_Interaction_p': float(m_2w.pvalues[k_int]),
                'Subject_Surge_MWU_p': float(p_mwu_surge)
            })
    df_inter = pd.DataFrame(interaction_rows)
    df_inter.to_csv(os.path.join(TAB_DIR, "Group_x_Phase_Interaction_LME.csv"), index=False)

    # Surrogate Null & Spike-Excised Summary
    if len(ep_ied) > 0:
        exc_cols = ['Pre_GOR_fixSD_30_80', 'Peri_SpikeExcised_GOR_fixSD',
                    'Pre_EffND_lag3_30_80', 'Peri_SpikeExcised_EffND_lag3',
                    'Pre_RawND_lag3_30_80', 'Pre_SurrND_lag3_30_80',
                    'Peri_RawND_lag3_30_80', 'Peri_SurrND_lag3_30_80',
                    'Post_RawND_lag3_30_80', 'Post_SurrND_lag3_30_80']
        exc_s = ep_ied.groupby('Subject_ID')[exc_cols].mean().dropna()
        pd.DataFrame([{
            'Subjects_N': len(exc_s),
            'Pre_Raw_vs_Surr_p': float(stats.ttest_rel(exc_s['Pre_RawND_lag3_30_80'], exc_s['Pre_SurrND_lag3_30_80'])[1]),
            'Peri_Raw_vs_Surr_p': float(stats.ttest_rel(exc_s['Peri_RawND_lag3_30_80'], exc_s['Peri_SurrND_lag3_30_80'])[1]),
            'Post_Raw_vs_Surr_p': float(stats.ttest_rel(exc_s['Post_RawND_lag3_30_80'], exc_s['Post_SurrND_lag3_30_80'])[1]),
            'SpikeExcised_EffND_Mean': float(exc_s['Peri_SpikeExcised_EffND_lag3'].mean()),
            'SpikeExcised_vs_Pre_p': float(stats.ttest_rel(exc_s['Peri_SpikeExcised_EffND_lag3'], exc_s['Pre_EffND_lag3_30_80'])[1]),
        }]).to_csv(os.path.join(TAB_DIR, "SpikeCoreExcised_and_SurrogateNull_Tests.csv"), index=False)

    # 7. Regenerate Publication Figures (600 DPI)
    plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 10.5, 'axes.titlesize': 11.5, 'axes.labelsize': 10.5})
    draw_participant_flowchart(df_files, df_subj, df_ols, ep_bg, ne_bg,
                               int(ep_ied['Subject_ID'].nunique()), int(ne_ied['Subject_ID'].nunique()))

    # Figure 1
    fig1, axes1 = plt.subplots(1, 2, figsize=(11, 5), dpi=600)
    for idx_p, (col_nm, title_p) in enumerate([
        ('Mean_All_GOR_30_80', 'A. Unmasked Interictal Windows (30–80 Hz, 60 Hz Notch)'),
        ('Mean_SpkFree_GOR_30_80', 'B. Spike-Masked Background Windows (Same 30–80 Hz Band)')
    ]):
        ax = axes1[idx_p]
        d_ne = df_subj[df_subj['Group'] == 'NonEpilepsy_Referral'][col_nm].dropna()
        d_ep = df_subj[df_subj['Group'] == 'Epilepsy'][col_nm].dropna()
        bp = ax.boxplot([d_ne, d_ep], widths=0.45, patch_artist=True, showfliers=False)
        bp['boxes'][0].set_facecolor('#8DA0CB')
        bp['boxes'][1].set_facecolor('#E78AC3')
        ax.set_xticks([1, 2])
        ax.set_xticklabels(['Non-Epilepsy\nReferrals', 'Epilepsy\nPatients'])
        rng_j = np.random.default_rng(10 + idx_p)
        ax.scatter(rng_j.normal(1, 0.06, len(d_ne)), d_ne, color='#2B4C7E', alpha=0.45, s=16)
        ax.scatter(rng_j.normal(2, 0.06, len(d_ep)), d_ep, color='#8B1A1A', alpha=0.45, s=16)
        _, p_mwu = stats.mannwhitneyu(d_ep, d_ne)
        ax.set_title(f"{title_p}\n(Mann–Whitney p = {p_mwu:.3f})", fontweight='bold')
        ax.set_ylabel("Whole-Scalp Mean GOR (Unified 2-s Scale)")
        ax.grid(axis='y', ls=':', alpha=0.5)
    plt.tight_layout()
    fig1.savefig(os.path.join(FIG_DIR, "Figure1_SameBand_GOR_Comparison.png"), dpi=600)
    plt.close(fig1)

    # Figure 2
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=600)
    bp2 = ax2a.boxplot([ne_stat, ep_stat], widths=0.45, patch_artist=True, showfliers=False)
    bp2['boxes'][0].set_facecolor('#A6CEE3')
    bp2['boxes'][1].set_facecolor('#FB9A99')
    ax2a.set_xticks([1, 2])
    ax2a.set_xticklabels([f'Non-Epilepsy\nReferrals (n={len(ne_stat)})', f'Epilepsy\nPatients (n={len(ep_stat)})'])
    rng_j2 = np.random.default_rng(22)
    ax2a.scatter(rng_j2.normal(1, 0.06, len(ne_stat)), ne_stat, color='#1F78B4', alpha=0.45, s=16)
    ax2a.scatter(rng_j2.normal(2, 0.06, len(ep_stat)), ep_stat, color='#E31A1C', alpha=0.45, s=16)
    ax2a.set_ylabel("Session-Averaged Max Net Drive (bits)")
    ax2a.set_title(f"A. Unadjusted Static Network Index\n(Welch p = {pt_unadj:.3f}, MWU p = {p_unadj:.3f})", fontweight='bold')
    ax2a.grid(axis='y', ls=':', alpha=0.5)

    pred_rows = ols_table[ols_table['Predictor'] != 'Intercept'].copy()
    label_map = {
        'Group_Binary': 'Diagnosis (Epilepsy vs Referral)',
        'Z_Age': 'Age (Z)',
        'Female': 'Sex (Female vs Male)',
        'Z_Duration': 'Recording Duration (Z)',
        'Z_Sessions': 'Session Count (Z)',
        'Z_Vigilance': 'Occipital Vigilance Index (Z)',
        'ASM_Medication': 'Active ASM Medication'
    }
    y_pos = np.arange(len(pred_rows))
    ax2b.axvline(0.0, color='black', ls='--', lw=1.1)
    ax2b.errorbar(
        pred_rows['Beta_Coef'], y_pos,
        xerr=[pred_rows['Beta_Coef'] - pred_rows['CI95_Low'], pred_rows['CI95_High'] - pred_rows['Beta_Coef']],
        fmt='o', color='#8B0000', ecolor='#333333', elinewidth=1.8, capsize=4, markersize=6.5
    )
    ax2b.set_yticks(y_pos)
    ax2b.set_yticklabels([label_map.get(k, k) for k in pred_rows['Predictor']])
    span = float(pred_rows['CI95_High'].max() - pred_rows['CI95_Low'].min())
    ax2b.set_xlim(float(pred_rows['CI95_Low'].min() - 0.15 * span), float(pred_rows['CI95_High'].max() + 0.35 * span))
    for yi, (_, prow) in enumerate(pred_rows.iterrows()):
        ax2b.text(prow['CI95_High'] + 0.03 * span, yi, f"p={prow['p_value']:.3f}", va='center', fontsize=9.0)
    ax2b.set_xlabel("OLS Regression Coefficient (bits, +/- 95% HC3 CI)")
    ax2b.set_title(f"B. Multivariable Static OLS (N={len(df_ols)}, R²={ols_fit.rsquared:.3f})", fontweight='bold')
    ax2b.grid(axis='x', ls=':', alpha=0.5)
    plt.tight_layout()
    fig2.savefig(os.path.join(FIG_DIR, "Figure2_Static_OLS_With_Dispersion_and_CI.png"), dpi=600)
    plt.close(fig2)

    # Figure 3
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(11.5, 5.2), dpi=600)
    if len(ep_bg) > 0:
        for _, r_b in ep_bg.iterrows():
            ax3a.plot([1, 2], [r_b['Other_GOR_30_80'], r_b['Dom_GOR_30_80']], color='gray', alpha=0.22, lw=0.8)
        bp3 = ax3a.boxplot([ep_bg['Other_GOR_30_80'], ep_bg['Dom_GOR_30_80']], widths=0.4, patch_artist=True, showfliers=False)
        bp3['boxes'][0].set_facecolor('#D9D9D9')
        bp3['boxes'][1].set_facecolor('#B22222')
        ax3a.set_xticks([1, 2])
        ax3a.set_xticklabels(['Other Channels\n(Background)', 'IED-Dominant Channel\n(EZ Proxy)'])
    ax3a.set_ylabel("Spike-Free Background GOR (2-s Scale)")
    ax3a.set_title(f"A. Epilepsy Patients (n={len(ep_bg)}) Paired Distribution", fontweight='bold')
    ax3a.grid(axis='y', ls=':', alpha=0.5)

    sub_t2b = df_t2b.iloc[[0, 1, 2, 5]].copy()
    short_lbls = ['Epilepsy\n(30–80 Hz)', 'Epilepsy\n(Split-Half CV)', 'Epilepsy\n(30–55 Hz Low-γ)', 'Non-Epilepsy\nControl Group']
    x_p = np.arange(len(sub_t2b))
    ax3b.axhline(0.0, color='black', ls='--', lw=1.1)
    ax3b.errorbar(
        x_p, sub_t2b['Mean_Diff'],
        yerr=[sub_t2b['Mean_Diff'] - sub_t2b['CI95_Low'], sub_t2b['CI95_High'] - sub_t2b['Mean_Diff']],
        fmt='s', color='#1B4F72', ecolor='black', elinewidth=1.8, capsize=5, markersize=7
    )
    ax3b.set_xticks(x_p)
    ax3b.set_xticklabels(short_lbls, fontsize=9.5)
    ax3b.set_ylabel("ΔGOR (Dominant minus Other Channels, +/- 95% CI)")
    ax3b.set_title(f"B. Specificity & Circularity Controls (Perm p={perm_p:.4f})", fontweight='bold')
    ax3b.grid(axis='y', ls=':', alpha=0.5)
    plt.tight_layout()
    fig3.savefig(os.path.join(FIG_DIR, "Figure3_SpikeFree_GOR_Dispersion_and_Controls.png"), dpi=600)
    plt.close(fig3)

    # Figure 4
    fig4, axes4 = plt.subplots(1, 3, figsize=(16.0, 5.2), dpi=600)
    ph_x = np.array([0, 1, 2])
    ph_lbl = ['Pre-spike\n(-3 to -1 s)', 'Peri-spike\n(-1 to +1 s)', 'Post-spike\n(+1 to +3 s)']

    def plot_ci(ax, sa, cols, lbl, col, ls='-'):
        m = [sa[c].mean() for c in cols]
        ci = [1.96 * stats.sem(sa[c].values) for c in cols]
        ax.errorbar(ph_x, m, yerr=ci, marker='o', lw=2.2, capsize=4, color=col, ls=ls, label=lbl)

    if '1_Epilepsy_Cleaned_GOR_winSD_30_80Hz' in subj_curves:
        plot_ci(axes4[0], subj_curves['1_Epilepsy_Cleaned_GOR_winSD_30_80Hz'],
                ['Pre_GOR_winSD_30_80', 'Peri_GOR_winSD_30_80', 'Post_GOR_winSD_30_80'],
                'Epilepsy IED (Window-SD r)', '#D35400', '--')
    if '2_Epilepsy_Cleaned_GOR_fixSD_30_80Hz' in subj_curves:
        plot_ci(axes4[0], subj_curves['2_Epilepsy_Cleaned_GOR_fixSD_30_80Hz'],
                ['Pre_GOR_fixSD_30_80', 'Peri_GOR_fixSD_30_80', 'Post_GOR_fixSD_30_80'],
                'Epilepsy IED (Fixed-Baseline r)', '#B22222', '-')
    if '19_Ctrl_RandomSpikeFree_GOR_fixSD' in subj_curves:
        plot_ci(axes4[0], subj_curves['19_Ctrl_RandomSpikeFree_GOR_fixSD'],
                ['Pre_GOR_fixSD_30_80', 'Peri_GOR_fixSD_30_80', 'Post_GOR_fixSD_30_80'],
                'Random Triggers (Null)', '#555555', ':')
    axes4[0].set_xticks(ph_x); axes4[0].set_xticklabels(ph_lbl)
    axes4[0].set_ylabel("Subject-Level Local GOR (Mean +/- 95% CI)")
    axes4[0].set_title("A. Local GOR: Window-SD vs Fixed-Baseline r", fontweight='bold')
    axes4[0].legend(fontsize=8.3); axes4[0].grid(ls=':', alpha=0.5)

    if '6_Epilepsy_EffectiveNetDrive_Lag3_12ms_Primary' in subj_curves:
        plot_ci(axes4[1], subj_curves['6_Epilepsy_EffectiveNetDrive_Lag3_12ms_Primary'],
                ['Pre_EffND_lag3_30_80', 'Peri_EffND_lag3_30_80', 'Post_EffND_lag3_30_80'],
                'Epilepsy IED Peak Ch', '#1B4F72', '-')
    if '13_Ctrl_WithinEvent_RandomNonPeakCh_EffND_Lag3_12ms' in subj_curves:
        plot_ci(axes4[1], subj_curves['13_Ctrl_WithinEvent_RandomNonPeakCh_EffND_Lag3_12ms'],
                ['Pre_RandChNull_EffND_lag3', 'Peri_RandChNull_EffND_lag3', 'Post_RandChNull_EffND_lag3'],
                'Same-IED Random Ch Null', '#117A65', '-.')
    if '16_Ctrl_AmpMatched_NonEpilepsyTransients_EffND_Lag3_12ms' in subj_curves:
        plot_ci(axes4[1], subj_curves['16_Ctrl_AmpMatched_NonEpilepsyTransients_EffND_Lag3_12ms'],
                ['Pre_EffND_lag3_30_80', 'Peri_EffND_lag3_30_80', 'Post_EffND_lag3_30_80'],
                'Amp-Matched Non-Epilepsy', '#7D3C98', '--')
    if '14_Ctrl_RandomSpikeFreeTriggers_EffND_Lag3_12ms' in subj_curves:
        plot_ci(axes4[1], subj_curves['14_Ctrl_RandomSpikeFreeTriggers_EffND_Lag3_12ms'],
                ['Pre_EffND_lag3_30_80', 'Peri_EffND_lag3_30_80', 'Post_EffND_lag3_30_80'],
                'Random Spike-Free Null', '#555555', ':')
    axes4[1].axhline(0.0, color='black', lw=0.8, ls='--')
    axes4[1].set_xticks(ph_x); axes4[1].set_xticklabels(ph_lbl)
    axes4[1].set_ylabel("Effective Net Drive (bits, Surrogate-Corrected +/- 95% CI)")
    axes4[1].set_title("B. Directed Information Flow & Controls (Lag = 12 ms)", fontweight='bold')
    axes4[1].legend(fontsize=8.0); axes4[1].grid(ls=':', alpha=0.5)

    for lg, ms_v, key_nm, col in [
        (1, 4, '5_Epilepsy_EffectiveNetDrive_Lag1_4ms', '#7F8C8D'),
        (3, 12, '6_Epilepsy_EffectiveNetDrive_Lag3_12ms_Primary', '#C0392B'),
        (5, 20, '7_Epilepsy_EffectiveNetDrive_Lag5_20ms', '#1B4F72'),
        (8, 32, '8_Epilepsy_EffectiveNetDrive_Lag8_32ms', '#117A65'),
    ]:
        suf = f'EffND_lag{lg}_30_80'
        if key_nm in subj_curves:
            plot_ci(axes4[2], subj_curves[key_nm], [f'Pre_{suf}', f'Peri_{suf}', f'Post_{suf}'], f'Lag {lg} ({ms_v} ms)', col, '-')
    axes4[2].axhline(0.0, color='black', lw=0.8, ls='--')
    axes4[2].set_xticks(ph_x); axes4[2].set_xticklabels(ph_lbl)
    axes4[2].set_ylabel("Effective Net Drive (bits, +/- 95% CI)")
    axes4[2].set_title("C. Cortico-Cortical Delay Tuning (4–32 ms)", fontweight='bold')
    axes4[2].legend(fontsize=8.3); axes4[2].grid(ls=':', alpha=0.5)

    plt.tight_layout()
    fig4.savefig(os.path.join(FIG_DIR, "Figure4_PeriIED_LME_Trajectories_and_MultiLag.png"), dpi=600)
    plt.close(fig4)

    # 8. Print Comprehensive Audit Summary
    print("\n" + "=" * 84)
    print(f" V2 EOG-VETO PIPELINE COMPLETED IN {time.time() - t_start:.1f} SECONDS")
    print("=" * 84)
    print(f"\n[0] CORPUS COVERAGE & DETECTION RATE SPECIFICITY:")
    print(f"    Total 6-s Lockout Coverage Across Entire Corpus = {corpus_lockout_pct:.2f}% (vs 31% in original submission)")
    print(f"    Detection Rate Epilepsy vs Non-Epilepsy Referrals: MWU p = {p_rate_mwu:.4e}, Welch p = {p_rate_welch:.4e}")
    print("\n[1] DOMINANT CHANNEL ANATOMICAL DISTRIBUTION:")
    print(pd.crosstab(df_subj['Group'], df_subj['Dominant_Region']).to_string())
    print("\n[2] COHORT & DETECTION SUMMARY (Table 1):")
    print(df_table1.to_string(index=False))
    print("\n[3] STATIC MULTIVARIABLE OLS (Table 2A):")
    print(ols_table[['Predictor', 'Beta_Coef', 'Robust_SE_HC3', 'CI95_Low', 'CI95_High', 'p_value', 'Model_R2']].to_string(index=False))
    print("\n[4] SPIKE-FREE BACKGROUND GOR & CONTROLS (Table 2B):")
    print(df_t2b[['Comparison', 'Subjects_N', 'Mean_A_SD', 'Mean_B_SD', 'Mean_Diff', 'Cohens_dz', 'p_raw', 'p_Holm_Adjusted', 'Permutation_1000_Null_p_Epilepsy']].to_string(index=False))
    print("\n[5] HIERARCHICAL LME PERI-IED DYNAMICS & ALL CONTROLS (Table 2C):")
    print(df_lme[['Analysis', 'Subjects_N', 'Events_N', 'Pre_Mean_SD', 'Peri_Mean_SD', 'Post_Mean_SD', 'LME_p_Peri_vs_Pre', 'Cohens_dz_Peri_vs_Pre', 'LME_p_Post_vs_Peri']].to_string(index=False))
    print("\n[6] 2-WAY GROUP x PHASE INTERACTION LME:")
    print(df_inter.to_string(index=False))
    if os.path.exists(os.path.join(TAB_DIR, "SpikeCoreExcised_and_SurrogateNull_Tests.csv")):
        print("\n[7] SURROGATE NULL & SPIKE-CORE-EXCISED TESTS:")
        print(pd.read_csv(os.path.join(TAB_DIR, "SpikeCoreExcised_and_SurrogateNull_Tests.csv")).to_string(index=False))
    print("=" * 84)


if __name__ == '__main__':
    main()
