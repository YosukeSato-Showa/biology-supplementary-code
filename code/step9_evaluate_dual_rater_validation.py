#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, sys, json, shutil, datetime
import numpy as np
import pandas as pd

BASE_DIR = os.environ.get("BIOLOGY_OUT_DIR", "./output")
R2_DIR = os.path.join(BASE_DIR, "round2_audit")
R2_VAL_DIR = os.path.join(R2_DIR, "blinded_validation_120")
KEY_CSV = os.path.join(R2_VAL_DIR, "CONFIDENTIAL_Blinded_120Epochs_Master_Key.csv")
META_JSON = os.path.join(R2_VAL_DIR, "Sampling_Frame_Weights_Metadata.json")

SEARCH_DIRS = [R2_VAL_DIR, os.environ.get("BIOLOGY_SCORES_DIR", "."), BASE_DIR]


def locate_latest_file(target_filename):
    found = []
    seen_real = set()
    for idx_d, d in enumerate(SEARCH_DIRS):
        p = os.path.join(d, target_filename)
        if os.path.isfile(p):
            rp = os.path.realpath(p)
            if rp not in seen_real:
                seen_real.add(rp)
                found.append((os.path.getmtime(p), -idx_d, p))
    if not found:
        raise FileNotFoundError(f"Could not find {target_filename} in {SEARCH_DIRS}")
    found.sort(reverse=True)
    print(f"[+] Located '{target_filename}':")
    for rank, (mt, _, fp) in enumerate(found):
        ts = datetime.datetime.fromtimestamp(mt).strftime("%Y-%m-%d %H:%M:%S")
        tag = " <-- SELECTED (latest)" if rank == 0 else ""
        print(f"    [{ts}] {fp}{tag}")
    return found[0][2]


def load_rater_csv(csv_path, canonical_rater_id):
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    score_col = None
    for cand in ("Visual_IED_Score_0or1", "Expert_Visual_IED", "Score", "IED"):
        if cand in df.columns:
            score_col = cand
            break
    if score_col is None:
        score_col = df.columns[-1]

    if "Validation_ID" not in df.columns:
        if "Blinded_Order" in df.columns:
            df["Validation_ID"] = [f"R2VAL_{int(i):03d}" for i in df["Blinded_Order"]]
        else:
            raise ValueError(f"Missing Validation_ID / Blinded_Order in {csv_path}: {list(df.columns)}")

    out = df[["Validation_ID", score_col]].copy()
    out["Validation_ID"] = out["Validation_ID"].astype(str).str.strip()
    out[score_col] = pd.to_numeric(out[score_col], errors="raise").astype(int)
    if not set(np.unique(out[score_col])).issubset({0, 1}):
        raise ValueError(f"Non-binary scores found in {csv_path}: {np.unique(out[score_col])}")
    if len(out) != 120 or out["Validation_ID"].nunique() != 120:
        raise ValueError(f"Expected 120 unique Validation_ID rows in {csv_path}, got {len(out)}")
    out = out.rename(columns={score_col: "Score"})
    out["Rater_ID"] = canonical_rater_id
    return out


def wilson_ci(k, n):
    if n == 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return (100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half))


def cohen_kappa_with_ci(y1, y2):
    y1 = np.asarray(y1, dtype=int)
    y2 = np.asarray(y2, dtype=int)
    n = len(y1)
    tp = int(np.sum((y1 == 1) & (y2 == 1)))
    fp = int(np.sum((y1 == 1) & (y2 == 0)))
    tn = int(np.sum((y1 == 0) & (y2 == 0)))
    fn = int(np.sum((y1 == 0) & (y2 == 1)))
    po = (tp + tn) / n
    p1, q1 = (tp + fp) / n, (tn + fn) / n
    p2, q2 = (tp + fn) / n, (tn + fp) / n
    pe = p1 * p2 + q1 * q2
    kap = float((po - pe) / max(1e-12, 1.0 - pe))
    p_mat = np.array([[tn / n, fn / n], [fp / n, tp / n]], dtype=np.float64)
    r_marg = p_mat.sum(axis=1)
    c_marg = p_mat.sum(axis=0)
    term1 = 0.0
    for i in range(2):
        term1 += p_mat[i, i] * ((1.0 - pe) - (r_marg[i] + c_marg[i]) * (1.0 - po)) ** 2
    term2 = 0.0
    for i in range(2):
        for j in range(2):
            if i != j:
                term2 += p_mat[i, j] * (r_marg[j] + c_marg[i]) ** 2
    var_k = (term1 + ((1.0 - po) ** 2) * term2 - (po * pe - 2.0 * pe + po) ** 2) / (n * max(1e-12, (1.0 - pe) ** 4))
    se = float(np.sqrt(max(0.0, var_k)))
    return kap, (max(-1.0, kap - 1.95996 * se), min(1.0, kap + 1.95996 * se))


def evaluate_rater(df_m, col_ref, label, meta):
    y_det = df_m["Detector_Call"].values.astype(int)
    y_exp = df_m[col_ref].values.astype(int)

    tp = int(np.sum((y_det == 1) & (y_exp == 1)))
    fp = int(np.sum((y_det == 1) & (y_exp == 0)))
    tn = int(np.sum((y_det == 0) & (y_exp == 0)))
    fn = int(np.sum((y_det == 0) & (y_exp == 1)))
    kap, kap_ci = cohen_kappa_with_ci(y_det, y_exp)

    ep_pos = df_m[df_m["Stratum"] == "Epilepsy_Pos"][col_ref].values.astype(int)
    ne_pos = df_m[df_m["Stratum"] == "NonEpilepsy_Referral_Pos"][col_ref].values.astype(int)
    ep_neg = df_m[df_m["Stratum"] == "Epilepsy_RandomNeg"][col_ref].values.astype(int)
    ne_neg = df_m[df_m["Stratum"] == "NonEpilepsy_Referral_RandomNeg"][col_ref].values.astype(int)
    all_pos = np.concatenate([ep_pos, ne_pos])
    all_neg = np.concatenate([ep_neg, ne_neg])

    def rate_ci(arr, count_zeros=False):
        k = int(np.sum(arr == 0)) if count_zeros else int(np.sum(arr == 1))
        n = len(arr)
        pct = 100.0 * k / n
        lo, hi = wilson_ci(k, n)
        return k, n, pct, lo, hi

    kep, nep, ppv_ep, ep_lo, ep_hi = rate_ci(ep_pos, False)
    kne, nne, ppv_ne, ne_lo, ne_hi = rate_ci(ne_pos, False)
    kap_p, nap_p, ppv_all, ap_lo, ap_hi = rate_ci(all_pos, False)
    kten_e, nten_e, npv_ep, nep_lo, nep_hi = rate_ci(ep_neg, True)
    kten_r, nten_r, npv_ne, nne_lo, nne_hi = rate_ci(ne_neg, True)
    kten_a, nten_a, npv_all, na_lo, na_hi = rate_ci(all_neg, True)

    N_ep1 = float(meta["Epilepsy_Detector_Pos_Windows"])
    N_ep0 = float(meta["Epilepsy_Detector_Neg_Windows"])
    N_ne1 = float(meta["Referral_Detector_Pos_Windows"])
    N_ne0 = float(meta["Referral_Detector_Neg_Windows"])

    def calc_ipw(pe1, pn1, pe0, pn0):
        tp_w = N_ep1 * pe1 + N_ne1 * pn1
        fp_w = N_ep1 * (1.0 - pe1) + N_ne1 * (1.0 - pn1)
        fn_w = N_ep0 * pe0 + N_ne0 * pn0
        tn_w = N_ep0 * (1.0 - pe0) + N_ne0 * (1.0 - pn0)
        w_ppv = 100.0 * tp_w / (N_ep1 + N_ne1)
        w_npv = 100.0 * tn_w / (N_ep0 + N_ne0)
        w_sens = 100.0 * tp_w / max(1e-9, tp_w + fn_w)
        w_spec = 100.0 * tn_w / max(1e-9, tn_w + fp_w)
        ep_sens = 100.0 * (N_ep1 * pe1) / max(1e-9, N_ep1 * pe1 + N_ep0 * pe0)
        ep_spec = 100.0 * (N_ep0 * (1.0 - pe0)) / max(1e-9, N_ep0 * (1.0 - pe0) + N_ep1 * (1.0 - pe1))
        ne_spec = 100.0 * (N_ne0 * (1.0 - pn0)) / max(1e-9, N_ne0 * (1.0 - pn0) + N_ne1 * (1.0 - pn1))
        return w_ppv, w_npv, w_sens, w_spec, ep_sens, ep_spec, ne_spec

    wv = calc_ipw(ep_pos.mean(), ne_pos.mean(), ep_neg.mean(), ne_neg.mean())
    rng = np.random.default_rng(20261203)
    n_boot = 10000
    bs = np.empty((n_boot, 7), dtype=np.float64)
    for b in range(n_boot):
        bs[b] = calc_ipw(
            rng.choice(ep_pos, size=nep, replace=True).mean(),
            rng.choice(ne_pos, size=nne, replace=True).mean(),
            rng.choice(ep_neg, size=nten_e, replace=True).mean(),
            rng.choice(ne_neg, size=nten_r, replace=True).mean(),
        )
    blo = np.percentile(bs, 2.5, axis=0)
    bhi = np.percentile(bs, 97.5, axis=0)

    print(f"\n--- [{label}] ---")
    print(f"  Unweighted Confusion (N=120)     : TP={tp}, FP={fp}, TN={tn}, FN={fn} | Acc={100*(tp+tn)/120:.1f}% | Unweighted kappa = {kap:.3f} [{kap_ci[0]:.3f}, {kap_ci[1]:.3f}]")
    print(f"  Epilepsy Detector+ PPV   (n={nep:2d})  : {kep:2d}/{nep:2d} = {ppv_ep:5.1f}% [95% Wilson CI: {ep_lo:.1f}-{ep_hi:.1f}%]")
    print(f"  Referral Detector+ PPV   (n={nne:2d})  : {kne:2d}/{nne:2d} = {ppv_ne:5.1f}% [95% Wilson CI: {ne_lo:.1f}-{ne_hi:.1f}%]")
    print(f"  Sampled Detector+ PPV    (n={nap_p:2d})  : {kap_p:2d}/{nap_p:2d} = {ppv_all:5.1f}% [95% Wilson CI: {ap_lo:.1f}-{ap_hi:.1f}%]")
    print(f"  Epilepsy Random-Neg NPV  (n={nten_e:2d})  : {kten_e:2d}/{nten_e:2d} (FN={nten_e-kten_e}) = {npv_ep:5.1f}% [95% Wilson CI: {nep_lo:.1f}-{nep_hi:.1f}%]")
    print(f"  Referral Random-Neg NPV  (n={nten_r:2d})  : {kten_r:2d}/{nten_r:2d} (FN={nten_r-kten_r}) = {npv_ne:5.1f}% [95% Wilson CI: {nne_lo:.1f}-{nne_hi:.1f}%]")
    print(f"  Pooled Random-Neg NPV    (n={nten_a:2d})  : {kten_a:2d}/{nten_a:2d} (FN={nten_a-kten_a}) = {npv_all:5.1f}% [95% Wilson CI: {na_lo:.1f}-{na_hi:.1f}%]")
    print(f"  IPW Corpus-Weighted PPV          : {wv[0]:5.1f}% [95% Boot CI: {blo[0]:.1f}-{bhi[0]:.1f}%]")
    print(f"  IPW Corpus-Weighted NPV          : {wv[1]:6.2f}% [95% Boot CI: {blo[1]:.2f}-{bhi[1]:.2f}%]")
    print(f"  IPW Corpus-Weighted Sensitivity  : {wv[2]:5.1f}% [95% Boot CI: {blo[2]:.1f}-{bhi[2]:.1f}%]")
    print(f"  IPW Corpus-Weighted Specificity  : {wv[3]:6.2f}% [95% Boot CI: {blo[3]:.2f}-{bhi[3]:.2f}%]")
    print(f"  IPW Epilepsy-Only Sens / Spec    : Sens={wv[4]:.1f}% [{blo[4]:.1f}-{bhi[4]:.1f}%] | Spec={wv[5]:.2f}% [{blo[5]:.2f}-{bhi[5]:.2f}%]")
    print(f"  IPW Referral-Only Specificity    : Spec={wv[6]:.2f}% [{blo[6]:.2f}-{bhi[6]:.2f}%]")

    return {
        "Reference": label,
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "Unweighted_Kappa": f"{kap:.3f} [{kap_ci[0]:.3f}, {kap_ci[1]:.3f}]",
        "Epilepsy_PPV": f"{ppv_ep:.1f}% ({kep}/{nep}; {ep_lo:.1f}-{ep_hi:.1f}%)",
        "Referral_PPV": f"{ppv_ne:.1f}% ({kne}/{nne}; {ne_lo:.1f}-{ne_hi:.1f}%)",
        "Epilepsy_NPV": f"{npv_ep:.1f}% ({kten_e}/{nten_e}; {nep_lo:.1f}-{nep_hi:.1f}%)",
        "Referral_NPV": f"{npv_ne:.1f}% ({kten_r}/{nten_r}; {nne_lo:.1f}-{nne_hi:.1f}%)",
        "Pooled_RandomNeg_NPV": f"{npv_all:.1f}% ({kten_a}/{nten_a}; {na_lo:.1f}-{na_hi:.1f}%)",
        "IPW_Corpus_PPV": f"{wv[0]:.1f}% ({blo[0]:.1f}-{bhi[0]:.1f}%)",
        "IPW_Corpus_NPV": f"{wv[1]:.2f}% ({blo[1]:.2f}-{bhi[1]:.2f}%)",
        "IPW_Corpus_Sensitivity": f"{wv[2]:.1f}% ({blo[2]:.1f}-{bhi[2]:.1f}%)",
        "IPW_Corpus_Specificity": f"{wv[3]:.2f}% ({blo[3]:.2f}-{bhi[3]:.2f}%)",
        "IPW_Epilepsy_Sensitivity": f"{wv[4]:.1f}% ({blo[4]:.1f}-{bhi[4]:.1f}%)",
        "IPW_Epilepsy_Specificity": f"{wv[5]:.2f}% ({blo[5]:.2f}-{bhi[5]:.2f}%)",
    }


def safe_sync(src, dst):
    if os.path.realpath(src) != os.path.realpath(dst):
        shutil.copy2(src, dst)


def main():
    print("=" * 90)
    print("=== RECALCULATING DUAL-RATER 120-EPOCH BLINDED VALIDATION ===")
    print("=" * 90)

    kawa_path = locate_latest_file("Scores_Independent_Rater_Kawauchi.csv")
    sato_path = locate_latest_file("Scores_Second_Rater_Sato.csv")

    df_key = pd.read_csv(KEY_CSV).sort_values("Blinded_Order").reset_index(drop=True)
    with open(META_JSON, "r") as f:
        meta = json.load(f)
    print("\n[+] Sampling Frame Weights Metadata:", json.dumps(meta))

    df_kawa = load_rater_csv(kawa_path, "Independent_Rater_Kawauchi")
    df_sato = load_rater_csv(sato_path, "Second_Rater_Sato")

    safe_sync(kawa_path, os.path.join(R2_VAL_DIR, "Scores_Independent_Rater_Kawauchi.csv"))
    safe_sync(sato_path, os.path.join(R2_VAL_DIR, "Scores_Second_Rater_Sato.csv"))

    df_m = df_key.merge(df_kawa[["Validation_ID", "Score"]].rename(columns={"Score": "Rater1_Kawauchi_IED"}), on="Validation_ID")
    df_m = df_m.merge(df_sato[["Validation_ID", "Score"]].rename(columns={"Score": "Rater2_Sato_IED"}), on="Validation_ID")
    df_m = df_m.sort_values("Blinded_Order").reset_index(drop=True)

    yk = df_m["Rater1_Kawauchi_IED"].values.astype(int)
    ys = df_m["Rater2_Sato_IED"].values.astype(int)
    df_m["Consensus_Both_IED"] = ((yk == 1) & (ys == 1)).astype(int)
    df_m["Consensus_Either_IED"] = ((yk == 1) | (ys == 1)).astype(int)

    rows_summary = []
    rows_summary.append(evaluate_rater(df_m, "Rater1_Kawauchi_IED", "Rater 1: Independent Epileptologist (Dr. Y. Kawauchi)", meta))
    rows_summary.append(evaluate_rater(df_m, "Rater2_Sato_IED", "Rater 2: Blinded Epilepsy Neurosurgeon (Prof. Y. Sato)", meta))
    rows_summary.append(evaluate_rater(df_m, "Consensus_Both_IED", "Joint Strict Consensus (Both Raters = 1)", meta))
    rows_summary.append(evaluate_rater(df_m, "Consensus_Either_IED", "Joint Inclusive Consensus (Either Rater = 1)", meta))

    ik, ik_ci = cohen_kappa_with_ci(yk, ys)
    raw_ag = 100.0 * np.mean(yk == ys)
    print("\n" + "=" * 90)
    print("=== INTER-RATER RELIABILITY (Dr. Y. Kawauchi vs. Prof. Y. Sato, N = 120 Epochs) ===")
    print(f"  Overall Raw Agreement : {int(np.sum(yk == ys))}/120 ({raw_ag:.1f}%)")
    print(f"  Inter-Rater Cohen's k : {ik:.3f} [95% CI: {ik_ci[0]:.3f}, {ik_ci[1]:.3f}]")
    print("  Cross-Tabulation (Kawauchi rows vs Sato cols):")
    print(pd.crosstab(pd.Series(yk, name="Kawauchi"), pd.Series(ys, name="Sato"), margins=True))
    print("\n  Stratum-wise Inter-Rater Agreement:")
    for st_nm in ("Epilepsy_Pos", "NonEpilepsy_Referral_Pos", "Epilepsy_RandomNeg", "NonEpilepsy_Referral_RandomNeg"):
        sub = df_m[df_m["Stratum"] == st_nm]
        ag_s = int(np.sum(sub["Rater1_Kawauchi_IED"] == sub["Rater2_Sato_IED"]))
        print(f"    {st_nm:32s}: {ag_s:2d}/{len(sub):2d} ({100*ag_s/len(sub):.1f}%) | Kawauchi+={int(sub['Rater1_Kawauchi_IED'].sum())}, Sato+={int(sub['Rater2_Sato_IED'].sum())}")
    print("=" * 90)

    pub_scores = os.path.join(R2_VAL_DIR, "Blinded_120Epochs_DualRater_Validation_Scores.csv")
    pub_summary = os.path.join(R2_VAL_DIR, "Round2_DualRater_Validation_Summary_Table.csv")
    df_m.to_csv(pub_scores, index=False)
    pd.DataFrame(rows_summary).to_csv(pub_summary, index=False)
    print(f"\n[+] Saved epoch-level dual-rater table : {pub_scores}")
    print(f"[+] Saved summary metrics table        : {pub_summary}")


if __name__ == "__main__":
    main()
