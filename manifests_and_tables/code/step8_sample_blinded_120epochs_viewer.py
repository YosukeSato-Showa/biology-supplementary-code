#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, base64, json, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy import signal

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1_core_preprocessing_and_gor import (
    TARGET_SFREQ, ICTAL_BUFFER_SEC, BIPOLAR_NAMES, FILTERS,
    load_and_extract_bipolar, parse_seizure_intervals, detect_ied_events_eogveto
)

warnings.filterwarnings("ignore")
BASE_DIR = os.environ.get("BIOLOGY_OUT_DIR", "./output")
TAB_DIR = os.path.join(BASE_DIR, "tables")
R2_VAL_DIR = os.path.join(BASE_DIR, "round2_audit", "blinded_validation_120")
os.makedirs(R2_VAL_DIR, exist_ok=True)

SOS_CLIN = signal.butter(3, [0.53, 70.0], btype="bandpass", fs=TARGET_SFREQ, output="sos")
WIN_10S = 2500  # 10.0 s at 250 Hz

# Exclude illustrative/tuning inspection files so validation is 100% disjoint (Major 4c)
TUNING_EXCLUDED_FILES = {"aaaaanog_s003_t001"}


def scan_candidates_worker(row_tuple):
    edf_path, grp, subj_id, sess_id, file_id = row_tuple
    if file_id in TUNING_EXCLUDED_FILES:
        return None
    bip, _, _, _ = load_and_extract_bipolar(edf_path)
    if bip is None:
        return None
    bip = signal.sosfiltfilt(FILTERS["n60"], bip, axis=1)
    bip = signal.sosfiltfilt(FILTERS["n120"], bip, axis=1)
    n_ch, n_times = bip.shape
    if n_times < WIN_10S:
        return None

    valid_mask = np.ones(n_times, dtype=bool)
    for (t0, t1) in parse_seizure_intervals(edf_path):
        valid_mask[max(0, int((t0 - ICTAL_BUFFER_SEC) * 250)): min(n_times, int((t1 + ICTAL_BUFFER_SEC) * 250))] = False
    if np.sum(valid_mask) < WIN_10S:
        return None

    _, _, _, locked_events, _ = detect_ied_events_eogveto(bip, valid_mask, TARGET_SFREQ)

    # Mark detector-positive refractory zones (+/- 3.0 s around each locked event)
    det_pos_mask = np.zeros(n_times, dtype=bool)
    pos_list = []
    for (tp, c_idx, ptp_uv) in locked_events:
        det_pos_mask[max(0, tp - 750): min(n_times, tp + 750)] = True
        if 1250 <= tp <= n_times - 1250:
            pos_list.append({
                "Group": grp, "Subject_ID": subj_id, "Session_ID": sess_id, "File_ID": file_id,
                "EDF_Path": edf_path, "Detector_Call": 1, "Stratum": f"{grp}_Pos",
                "Center_Sample_250Hz": int(tp), "Center_Time_s": round(tp / 250.0, 3),
                "Primary_Channel": BIPOLAR_NAMES[int(c_idx)], "Primary_Ch_Idx": int(c_idx),
                "Peak_uV": round(float(ptp_uv), 2),
            })

    # Sample up to 3 truly random detector-negative time points per file across ALL valid interictal samples
    # (NOT restricted to spike-free silence! Includes sub-threshold transients, EOG-vetoed blinks, EMG-vetoed bursts!)
    rng_f = np.random.default_rng(abs(hash(file_id + "_r2neg")) % (2**32))
    neg_valid = np.where(valid_mask & (~det_pos_mask))[0]
    neg_valid = neg_valid[(neg_valid >= 1250) & (neg_valid <= n_times - 1250)]
    neg_list = []
    if len(neg_valid) > 0:
        picks = rng_f.choice(neg_valid, size=min(3, len(neg_valid)), replace=False)
        for nt in picks:
            nt = int(nt)
            # Identify channel with largest absolute deflection at cursor (+/- 100 ms) so rater knows which lead to inspect alongside full 18-ch page
            ch_max = int(np.argmax(np.ptp(bip[:, nt - 25: nt + 26], axis=1)))
            ptp_n = float(np.ptp(bip[ch_max, nt - 25: nt + 26]) * 1e6)
            neg_list.append({
                "Group": grp, "Subject_ID": subj_id, "Session_ID": sess_id, "File_ID": file_id,
                "EDF_Path": edf_path, "Detector_Call": 0, "Stratum": f"{grp}_RandomNeg",
                "Center_Sample_250Hz": nt, "Center_Time_s": round(nt / 250.0, 3),
                "Primary_Channel": BIPOLAR_NAMES[ch_max], "Primary_Ch_Idx": ch_max,
                "Peak_uV": round(ptp_n, 2),
            })

    return {"pos": pos_list, "neg": neg_list, "grp": grp, "interictal_s": float(np.sum(valid_mask)) / 250.0, "n_locked": len(locked_events)}


def extract_10s_payload(args):
    b_idx, row = args
    bip, _, _, _ = load_and_extract_bipolar(row["EDF_Path"])
    bip = signal.sosfiltfilt(FILTERS["n60"], bip, axis=1)
    bip = signal.sosfiltfilt(FILTERS["n120"], bip, axis=1)
    bip = signal.sosfiltfilt(SOS_CLIN, bip, axis=1)
    c_pt = int(row["Center_Sample_250Hz"])
    s0 = c_pt - 1250
    s1 = c_pt + 1250
    seg_uv = bip[:, s0:s1] * 1e6
    q_i16 = np.clip(np.round(seg_uv * 10.0), -32000, 32000).astype("<i2")
    return b_idx, {
        "b_idx": b_idx,
        "vid": row["Validation_ID"],
        "n_pts": 2500,
        "dur_sec": 10.0,
        "cursor_sec": 5.0,
        "prim_ch": int(row["Primary_Ch_Idx"]),
        "prim_name": row["Primary_Channel"],
        "b64": base64.b64encode(q_i16.tobytes()).decode("ascii"),
    }


STANDALONE_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Blinded 10-s 18-Ch Clinical EEG Validation (N = 120 Epochs — __RATER_TAG__)</title>
<style>
  body { font-family: 'Segoe UI', Arial, sans-serif; background: #EAECEE; margin: 0; padding: 8px 14px; user-select: none; }
  .topbar { display: flex; align-items: center; justify-content: space-between; background: #1C2833; color: white; padding: 8px 16px; border-radius: 6px; margin-bottom: 6px; }
  .title { font-size: 15px; font-weight: bold; }
  .controls { display: flex; gap: 6px; align-items: center; font-size: 13px; }
  .ctrl-btn { background: #34495E; color: white; border: 1px solid #5D6D7E; padding: 5px 10px; border-radius: 4px; cursor: pointer; font-weight: bold; }
  .ctrl-btn.active { background: #2874A6; border-color: #85C1E9; }
  .canvas-wrap { background: #FFFDF9; border: 1px solid #ABB2B9; border-radius: 6px; overflow: hidden; text-align: center; }
  canvas { display: block; width: 100%; height: 735px; }
  .bottombar { display: flex; justify-content: center; align-items: center; gap: 18px; margin-top: 8px; }
  .rate-btn { font-size: 17px; font-weight: bold; padding: 11px 28px; border: none; border-radius: 6px; cursor: pointer; }
  .btn-back { background: #D68910; color: white; font-size: 14px; padding: 11px 18px; }
  .btn-non { background: #566573; color: white; }
  .btn-ied { background: #1E8449; color: white; }
  .hint { font-size: 13px; color: #2C3E50; text-align: center; margin-top: 4px; }
  .done-box { background: white; max-width: 820px; margin: 30px auto; padding: 28px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.12); text-align: center; }
  textarea { width: 100%; height: 220px; font-family: monospace; font-size: 12px; margin-top: 12px; }
</style>
</head>
<body>
<div id="main-ui">
  <div class="topbar">
    <div class="title" id="hdr">Loading...</div>
    <div class="controls">
      <span>Rater: <b>__RATER_TAG__</b> | 感度 (↑/↓):</span>
      <button class="ctrl-btn" onclick="setScale(50)">50 μV</button>
      <button class="ctrl-btn" onclick="setScale(75)">75 μV</button>
      <button class="ctrl-btn active" onclick="setScale(100)">100 μV</button>
      <button class="ctrl-btn" onclick="setScale(150)">150 μV</button>
      <button class="ctrl-btn" onclick="setScale(200)">200 μV</button>
      <span style="margin-left:8px;">時間軸 (Z):</span>
      <button class="ctrl-btn active" id="tb10" onclick="toggleZoom(false)">10秒 / 頁</button>
      <button class="ctrl-btn" id="tb4" onclick="toggleZoom(true)">4秒 拡大</button>
    </div>
  </div>
  <div class="canvas-wrap"><canvas id="eegCanvas" width="1650" height="820"></canvas></div>
  <div class="bottombar">
    <button class="rate-btn btn-back" onclick="goBack()">← 1つ戻る (Backspace)</button>
    <button class="rate-btn btn-non" onclick="rate(0)">0 : 非IED [背景・睡眠波・眼電・筋電アーチファクト] (Key: 0)</button>
    <button class="rate-btn btn-ied" onclick="rate(1)">1 : 皮質IED [棘波・鋭波] (Key: 1)</button>
  </div>
  <div class="hint">中央の赤破線 (t = 0.0 s; ★赤ラベル誘導および全18ch空間分布) に真の皮質てんかん性放電 (IED) があるか判定してください。</div>
</div>
<div id="done-ui" style="display:none;"></div>
<script>
const EPOCHS = __EPOCHS_JSON__;
const RATER_TAG = "__RATER_TAG__";
const CH_NAMES = ["FP1-F7","F7-T3","T3-T5","T5-O1","FP2-F8","F8-T4","T4-T6","T6-O2","FP1-F3","F3-C3","C3-P3","P3-O1","FP2-F4","F4-C4","C4-P4","P4-O2","FZ-CZ","CZ-PZ"];
const CHAIN_BG = [0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3, 4,4];
const SCALES = [50, 75, 100, 150, 200];
let curIdx = 0, scaleUV = 100, zoom4s = false, ratings = {};

function decodeSamples(ep) {
  if (ep.samples) return;
  const bin = atob(ep.b64);
  const bytes = new Uint8Array(bin.length);
  for (let k = 0; k < bin.length; k++) bytes[k] = bin.charCodeAt(k);
  ep.samples = new Int16Array(bytes.buffer);
  delete ep.b64;
}
function setScale(v) {
  scaleUV = v;
  document.querySelectorAll('.controls .ctrl-btn').forEach(b => {
    if (b.innerText.includes('μV')) b.classList.toggle('active', b.innerText === v + ' μV');
  });
  draw();
}
function toggleZoom(f) {
  zoom4s = (f !== undefined) ? f : !zoom4s;
  document.getElementById('tb10').classList.toggle('active', !zoom4s);
  document.getElementById('tb4').classList.toggle('active', zoom4s);
  draw();
}
function show() {
  if (curIdx >= EPOCHS.length) { finish(); return; }
  const ep = EPOCHS[curIdx];
  decodeSamples(ep);
  if (curIdx + 1 < EPOCHS.length) decodeSamples(EPOCHS[curIdx + 1]);
  document.getElementById('hdr').innerText = `Blinded Epoch ${ep.vid} (${curIdx+1} / ${EPOCHS.length})  |  Cursor Lead: ★ ${ep.prim_name}  (0.53–70 Hz, 60/120 Hz Notch, Negative-Up)`;
  draw();
}
function draw() {
  const ep = EPOCHS[curIdx];
  const cv = document.getElementById('eegCanvas'), ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height, padL = 98, padR = 56, padT = 22, padB = 28;
  const plotW = W - padL - padR, plotH = H - padT - padB, rowH = plotH / 18;
  ctx.fillStyle = '#FFFDF9'; ctx.fillRect(0, 0, W, H);
  const bandColors = ['#FFFFFF', '#F4F8FB', '#FFFFFF', '#F4F8FB', '#F9F5FA'];
  for (let c = 0; c < 18; c++) { ctx.fillStyle = bandColors[CHAIN_BG[c]]; ctx.fillRect(padL, padT + c * rowH, plotW, rowH); }
  ctx.strokeStyle = '#ABB2B9'; ctx.lineWidth = 1.0;
  [4,8,12,16].forEach(b => { const y = padT + b * rowH; ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + plotW, y); ctx.stroke(); });
  let tStart = zoom4s ? 3.0 : 0.0, tEnd = zoom4s ? 7.0 : 10.0, visDur = tEnd - tStart;
  for (let t = Math.ceil(tStart*5)/5.0; t <= tEnd + 1e-6; t += 0.2) {
    const x = padL + ((t - tStart) / visDur) * plotW, isSec = Math.abs(t - Math.round(t)) < 0.01;
    ctx.beginPath(); ctx.strokeStyle = isSec ? '#D5DBDB' : '#EAECEE'; ctx.lineWidth = isSec ? 1.1 : 0.8;
    ctx.setLineDash(isSec ? [] : [2,3]); ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH); ctx.stroke();
    if (isSec) { ctx.fillStyle = '#566573'; ctx.font = '11px Arial'; ctx.textAlign = 'center'; const rt = (t - 5.0).toFixed(1); ctx.fillText((rt>=0?'+':'')+rt+'s', x, H - 8); }
  }
  ctx.setLineDash([]);
  const curX = padL + ((5.0 - tStart) / visDur) * plotW, bHalf = (0.15 / visDur) * plotW;
  ctx.fillStyle = 'rgba(231,76,60,0.09)'; ctx.fillRect(curX - bHalf, padT, 2 * bHalf, plotH);
  ctx.strokeStyle = 'rgba(192,57,43,0.85)'; ctx.lineWidth = 1.6; ctx.setLineDash([5,4]);
  ctx.beginPath(); ctx.moveTo(curX, padT); ctx.lineTo(curX, padT + plotH); ctx.stroke(); ctx.setLineDash([]);
  const sIdx = Math.max(0, Math.floor(tStart * 250)), eIdx = Math.min(2499, Math.ceil(tEnd * 250)), pxPerUV = (rowH * 0.65) / scaleUV;
  for (let c = 0; c < 18; c++) {
    const yC = padT + (c + 0.5) * rowH, isT = (c === ep.prim_ch);
    ctx.fillStyle = isT ? '#C0392B' : '#1C2833'; ctx.font = isT ? 'bold 13px Arial' : 'bold 12px Arial'; ctx.textAlign = 'right';
    ctx.fillText((isT ? '★ ' : '') + CH_NAMES[c], padL - 8, yC + 4);
    ctx.strokeStyle = isT ? '#B03A2E' : '#17202A'; ctx.lineWidth = isT ? 1.55 : 1.05; ctx.beginPath();
    const off = c * 2500;
    for (let p = sIdx; p <= eIdx; p++) {
      const x = padL + ((p/250.0 - tStart) / visDur) * plotW;
      const uV = ep.samples[off + p] * 0.1;
      const dy = Math.max(-rowH * 1.6, Math.min(rowH * 1.6, uV * pxPerUV));
      if (p === sIdx) ctx.moveTo(x, yC + dy); else ctx.lineTo(x, yC + dy);
    }
    ctx.stroke();
  }
}
function rate(v) { if (curIdx >= EPOCHS.length) return; ratings[curIdx] = v; curIdx++; show(); }
function goBack() { if (curIdx > 0) { curIdx--; show(); } }
function finish() {
  let csv = "Blinded_Order,Validation_ID,Rater_ID,Visual_IED_Score_0or1\n";
  for (let i = 0; i < EPOCHS.length; i++) csv += `${i+1},${EPOCHS[i].vid},${RATER_TAG},${ratings[i]}\n`;
  const blob = new Blob([csv], {type: 'text/csv'});
  const url = URL.createObjectURL(blob);
  document.getElementById('main-ui').style.display = 'none';
  const d = document.getElementById('done-ui'); d.style.display = 'block';
  d.innerHTML = `<div class="done-box"><h2>120エポック採点完了 (${RATER_TAG})</h2>
    <p><a href="${url}" download="Blinded_120Epochs_Scores_${RATER_TAG}.csv" style="display:inline-block;background:#1E8449;color:white;padding:12px 24px;border-radius:6px;text-decoration:none;font-weight:bold;">CSVファイルをダウンロード (Blinded_120Epochs_Scores_${RATER_TAG}.csv)</a></p>
    <p>または以下のCSVテキストをそのままコピーして保存・共有してください：</p>
    <textarea readonly onclick="this.select()">${csv}</textarea></div>`;
}
document.addEventListener('keydown', (e) => {
  if (e.key === '1' || e.key === 'y' || e.key === 'Y') rate(1);
  else if (e.key === '0' || e.key === 'n' || e.key === 'N') rate(0);
  else if (e.key === 'Backspace') { e.preventDefault(); goBack(); }
  else if (e.key === 'z' || e.key === 'Z') toggleZoom();
  else if (e.key === 'ArrowUp') { e.preventDefault(); const i = SCALES.indexOf(scaleUV); if (i > 0) setScale(SCALES[i-1]); }
  else if (e.key === 'ArrowDown') { e.preventDefault(); const i = SCALES.indexOf(scaleUV); if (i < SCALES.length-1) setScale(SCALES[i+1]); }
});
show();
</script>
</body>
</html>
"""


def main():
    df_mf = pd.read_csv(os.path.join(TAB_DIR, "Public_Repository_Full_2821_EDF_Manifest.csv"))
    inc = df_mf[df_mf["Status"] == "Included"].copy()
    tasks = [(r["EDF_Path"], r["Group"], r["Subject_ID"], r["Session_ID"], r["File_ID"]) for _, r in inc.iterrows()]

    print(f"[*] Scanning all {len(tasks)} retained EDFs for unbiased positive & random detector-negative pools...")
    pos_ep, pos_ne, neg_ep, neg_ne = [], [], [], []
    dur_ep, dur_ne, n_det_ep, n_det_ne = 0.0, 0.0, 0, 0
    with ProcessPoolExecutor(max_workers=20) as ex:
        for res in ex.map(scan_candidates_worker, tasks):
            if res is None:
                continue
            if res["grp"] == "Epilepsy":
                pos_ep.extend(res["pos"]); neg_ep.extend(res["neg"])
                dur_ep += res["interictal_s"]; n_det_ep += res["n_locked"]
            else:
                pos_ne.extend(res["pos"]); neg_ne.extend(res["neg"])
                dur_ne += res["interictal_s"]; n_det_ne += res["n_locked"]

    rng = np.random.default_rng(20261203)
    df_pe = pd.DataFrame(pos_ep).sample(n=40, random_state=20261203)
    df_pn = pd.DataFrame(pos_ne).sample(n=30, random_state=20261203)
    df_ne = pd.DataFrame(neg_ep).sample(n=30, random_state=20261203)
    df_nn = pd.DataFrame(neg_ne).sample(n=20, random_state=20261203)

    df_120 = pd.concat([df_pe, df_pn, df_ne, df_nn], ignore_index=True)
    # Shuffle into a single blinded sequence
    df_120 = df_120.sample(frac=1.0, random_state=20261204).reset_index(drop=True)
    df_120["Blinded_Order"] = np.arange(1, len(df_120) + 1)
    df_120["Validation_ID"] = [f"R2VAL_{i:03d}" for i in df_120["Blinded_Order"]]

    # Save Sampling Weights metadata for Inverse-Probability Weighted Sensitivity/Specificity (Major 4a)
    # Total non-overlapping 6.0-s decision windows across corpus:
    tot_win_ep = dur_ep / 6.0
    tot_win_ne = dur_ne / 6.0
    weights_meta = {
        "Epilepsy_Total_6s_Windows": round(tot_win_ep, 1),
        "Epilepsy_Detector_Pos_Windows": int(n_det_ep),
        "Epilepsy_Detector_Neg_Windows": round(tot_win_ep - n_det_ep, 1),
        "Referral_Total_6s_Windows": round(tot_win_ne, 1),
        "Referral_Detector_Pos_Windows": int(n_det_ne),
        "Referral_Detector_Neg_Windows": round(tot_win_ne - n_det_ne, 1),
        "Sampled_Epilepsy_Pos": 40,
        "Sampled_Referral_Pos": 30,
        "Sampled_Epilepsy_RandomNeg": 30,
        "Sampled_Referral_RandomNeg": 20,
    }
    with open(os.path.join(R2_VAL_DIR, "Sampling_Frame_Weights_Metadata.json"), "w") as f:
        json.dump(weights_meta, f, indent=2)

    key_cols = ["Blinded_Order", "Validation_ID", "Stratum", "Group", "Detector_Call", "Subject_ID", "Session_ID", "File_ID", "Center_Sample_250Hz", "Center_Time_s", "Primary_Channel", "Primary_Ch_Idx", "Peak_uV"]
    df_120[key_cols].to_csv(os.path.join(R2_VAL_DIR, "CONFIDENTIAL_Blinded_120Epochs_Master_Key.csv"), index=False)

    print("[*] Rendering 120 blinded 10-s 18-ch TCP epochs into standalone HTML5 clinical viewers...")
    ext_tasks = [(i, row) for i, row in df_120.iterrows()]
    payloads = [None] * len(ext_tasks)
    with ProcessPoolExecutor(max_workers=20) as ex:
        for idx, pl in ex.map(extract_10s_payload, ext_tasks):
            payloads[idx] = pl

    json_str = json.dumps(payloads, separators=(",", ":"))
    for rater_tag in ("Rater1_Sato", "Rater2_Independent"):
        html_out = STANDALONE_HTML_TEMPLATE.replace("__EPOCHS_JSON__", json_str).replace("__RATER_TAG__", rater_tag)
        out_p = os.path.join(R2_VAL_DIR, f"Blinded_120Epochs_{rater_tag}.html")
        with open(out_p, "w", encoding="utf-8") as f:
            f.write(html_out)
        print(f"[+] Saved {out_p} ({os.path.getsize(out_p)/1024/1024:.1f} MB)")

    print("\n[+] Ready! Open Blinded_120Epochs_Rater1_Sato.html (and Blinded_120Epochs_Rater2_Independent.html) in any browser to score.")
    print("    Sampling frame summary:", weights_meta)


if __name__ == "__main__":
    main()
