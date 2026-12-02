"""E2 退化參數稽核：估計 jpeg / blur / lowres 三種退化的參數範圍。

只讀 dataset/train 與 dataset/train_labels.csv（以及 outputs/data_audit/per_image.csv）；
不讀取 dataset/submission。輸出到 outputs/e2_degradation_audit/。
對照組：clean 且為 PNG 的圖，每個 label 隨機抽 200 張（seed 0）。
前一半（100）做參考/質心，後一半（100）做留出驗證。
"""
import io
import math
import os
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TRAIN_DIR = os.path.join(ROOT, "dataset", "train")
AUDIT_CSV = os.path.join(ROOT, "outputs", "data_audit", "per_image.csv")
OUT_DIR = os.path.join(ROOT, "outputs", "e2_degradation_audit")
SEED = 0
N_CTRL = 200

STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99], dtype=np.float64)

JPEG_Q = [10, 20, 30, 40, 50, 60, 70, 80, 90]
BLUR_S = [0.5, 1.0, 1.5, 2.0, 3.0]
LOW_K = [2, 3, 4]
RES = {"nearest": Image.NEAREST, "bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC,
       "lanczos": Image.LANCZOS, "box": Image.BOX}
DOWN_M = ["nearest", "bilinear", "bicubic", "lanczos", "box"]
UP_M = ["nearest", "bilinear", "bicubic", "lanczos"]
SZ = 224

# ---------------------------------------------------------------- 特徵

C8 = np.array([[(math.sqrt(1 / 8) if u == 0 else math.sqrt(2 / 8)) * math.cos((2 * x + 1) * u * math.pi / 16)
                for x in range(8)] for u in range(8)])
POS = [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (2, 1), (1, 2)]
POS_STD = np.array([STD_LUMA[u * 8 + v] for u, v in POS])
S_CAND = np.arange(2, 65)
RB = 32
_IDX = {}
BANDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]


def radial_index(h, w):
    if (h, w) not in _IDX:
        fy = np.fft.fftfreq(h)
        fx = np.fft.fftfreq(w)
        r = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / 0.5
        idx = np.where(r < 1.0, (r * RB).astype(int), -1)
        win = np.outer(np.hanning(h), np.hanning(w))
        _IDX[(h, w)] = (r, idx, win)
    return _IDX[(h, w)]


def blockiness(gray):
    def one(d):
        k = np.arange(d.shape[-1])
        m = (k % 8) == 7
        o = d[..., ~m].mean()
        return d[..., m].mean() / o if o > 0 else np.nan
    h = one(np.abs(np.diff(gray, axis=1)))
    v = one(np.abs(np.diff(gray, axis=0)).T)
    return float(np.nanmean([h, v]))


def phase_profile(gray):
    d = np.abs(np.diff(gray, axis=1)).mean(axis=0)
    ph = np.array([d[np.arange(len(d)) % 8 == p].mean() for p in range(8)])
    return ph / ph.mean()


def block_coefs(g, off):
    g = g[off:, off:]
    h = (g.shape[0] // 8) * 8
    w = (g.shape[1] // 8) * 8
    b = g[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)
    return np.einsum("ux,abxy,vy->abuv", C8, b, C8)


def step_scores(x):
    ph = np.exp(-2j * np.pi * x[:, None] / S_CAND[None, :])
    return np.abs(ph.mean(axis=0))


def dct_quality(g):
    """以 8x8 DCT 係數的量化週期性反推 IJG quality；回傳 (q 或 nan, 證據強度)。"""
    g0 = g - 128.0
    ca = block_coefs(g0, 0)
    cb = block_coefs(g0, 4)
    steps, ev = [], []
    for (u, v) in POS:
        d = step_scores(ca[:, :, u, v].ravel()) - step_scores(cb[:, :, u, v].ravel())
        m = d.max()
        ev.append(m)
        if m < 0.05:
            steps.append(np.nan)
        else:
            steps.append(S_CAND[np.where(d >= 0.6 * m)[0].max()])
    steps = np.array(steps, dtype=np.float64)
    evidence = float(np.median(ev))
    ok = np.isfinite(steps)
    if ok.sum() < 3:
        return np.nan, evidence
    costs = []
    for q in range(5, 99):
        sc = 5000 / q if q < 50 else 200 - 2 * q
        sq = np.maximum(1, np.floor((POS_STD * sc + 50) / 100))
        costs.append(np.abs(np.log(steps[ok] / sq[ok])).sum())
    costs = np.array(costs)
    best = np.where(costs <= costs.min() + 1e-9)[0] + 5
    return float(np.mean(best)), evidence


def feats(im, dct=False):
    rgb = np.asarray(im.convert("RGB"))
    g = np.asarray(im.convert("L"), dtype=np.float64)
    h, w = g.shape
    r, idx, win = radial_index(h, w)
    P = np.abs(np.fft.fft2((g - g.mean()) * win)) ** 2
    m = idx >= 0
    sums = np.bincount(idx[m], weights=P[m], minlength=RB)[:RB]
    cnts = np.bincount(idx[m], minlength=RB)[:RB]
    tot = sums.sum()
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    band = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        mm = (r >= lo) & (r < hi)
        band.append(P[mm].sum() / tot)
    dup = 0.5 * ((rgb[:, 1:] == rgb[:, :-1]).all(axis=2).mean() + (rgb[1:] == rgb[:-1]).all(axis=2).mean())
    out = dict(
        lap_var=float(lap.var()),
        hf_ratio=float(sums[RB // 2:].sum() / tot),
        blockiness=blockiness(g),
        dup=float(dup),
        logprof=np.log10(sums / cnts + 1e-12),
        logband=np.log10(np.array(band) + 1e-12),
    )
    if dct:
        out["dct_q"], out["dct_ev"] = dct_quality(g)
    return out


FC = (np.arange(RB) + 0.5) / RB * 0.5  # bin 中心頻率 (cycles/pixel)
FM = (FC >= 0.05) & (FC <= 0.40)


def blur_sigma(logprof, ref):
    d = logprof - ref
    slope = np.polyfit(FC[FM] ** 2, d[FM], 1)[0]
    a = max(-slope, 0.0)  # log10 比值 = -(4 pi^2 sigma^2 / ln10) f^2
    return math.sqrt(a * math.log(10) / (4 * math.pi ** 2))


def lowres_vec(f):
    return np.concatenate([f["logband"], [f["dup"] * 5]])


# ---------------------------------------------------------------- 輸出輔助

def md(df, floatfmt=3):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append("-" if not np.isfinite(v) else f"{v:.{floatfmt}f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def quant(s, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
    s = pd.Series(s).dropna()
    return [s.quantile(q) for q in qs] if len(s) else [np.nan] * len(qs)


def q5(name):
    return {f"{name}_p{int(q * 100)}": 0 for q in (0.05, 0.25, 0.5, 0.75, 0.95)}


def top(series, n=10):
    vc = series.value_counts()
    return ", ".join(f"{k} ({v / len(series):.1%})" for k, v in vc.head(n).items())


def dist(series):
    return ", ".join(f"{k}: {v}" for k, v in series.value_counts().items())


def load(fn):
    with Image.open(os.path.join(TRAIN_DIR, fn)) as im:
        im.load()
        return im.convert("RGB")


# ---------------------------------------------------------------- 主流程

def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    pi = pd.read_csv(AUDIT_CSV, dtype={"id": str})
    pi["file"] = pi["id"] + pi["ext"]
    rng = np.random.RandomState(SEED)

    # ---- 1. 格式／尺寸／色彩模式（全量，沿用 data_audit/per_image.csv）
    rows = []
    for (deg, lab, fmt), g in pi.groupby(["degradation", "label", "fmt"]):
        se = np.minimum(g.width, g.height)
        qs = g["jpeg_quality_est"].dropna()
        rows.append(dict(degradation=deg, label=lab, fmt=fmt, n=len(g), mode=dist(g["mode"]),
                         top10_sizes=top(g.width.astype(str) + "x" + g.height.astype(str)),
                         short_edge_min=int(se.min()), short_edge_median=float(se.median()),
                         short_edge_max=int(se.max()),
                         square_ratio=float((g.width == g.height).mean()),
                         jpeg_q_dist=dist(qs.astype(int)) if len(qs) else "-"))
    t1 = pd.DataFrame(rows)
    t1.to_csv(os.path.join(OUT_DIR, "table1_format_size.csv"), index=False)

    # ---- 2. 樣本集
    png_clean = pi[(pi.degradation == "clean") & (pi.fmt == "png")]
    ctrl = {}
    for lab in (0, 1):
        sub = png_clean[png_clean.label == lab].reset_index(drop=True)
        ctrl[lab] = sub.iloc[rng.choice(len(sub), N_CTRL, replace=False)].reset_index(drop=True)
    print(f"load control images {time.time() - t0:.0f}s", flush=True)
    ctrl_imgs = {lab: [load(f) for f in ctrl[lab].file] for lab in (0, 1)}
    half = N_CTRL // 2

    # 參考頻譜（前一半、各 label）
    base_feats = {lab: [feats(im, dct=True) for im in ctrl_imgs[lab]] for lab in (0, 1)}
    ref = {lab: np.mean([f["logprof"] for f in base_feats[lab][:half]], axis=0) for lab in (0, 1)}

    # ---- 3. 校準：已知參數退化 clean 圖
    calib = []  # dict(kind,param,label,half,feat)

    def add(kind, param, lab, i, im, dct=False):
        f = feats(im, dct=dct)
        calib.append(dict(kind=kind, param=param, label=lab, half="A" if i < half else "B", f=f))

    for lab in (0, 1):
        for i, im in enumerate(ctrl_imgs[lab]):
            add("clean", "-", lab, i, im, dct=False)
            for q in JPEG_Q:
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=q)
                buf.seek(0)
                add("jpeg", q, lab, i, Image.open(buf).convert("RGB"), dct=True)
            for s in BLUR_S:
                add("blur", s, lab, i, im.filter(ImageFilter.GaussianBlur(s)))
            for k in LOW_K:
                small = (round(SZ / k), round(SZ / k))
                for dm in DOWN_M:
                    sm = im.resize(small, RES[dm])
                    for um in UP_M:
                        add("lowres", f"{k}|{dm}|{um}", lab, i, sm.resize((SZ, SZ), RES[um]))
        print(f"calib label {lab} done {time.time() - t0:.0f}s", flush=True)

    # ---- 4. 退化樣本
    deg_rows = []
    for deg in ("jpeg", "blur", "lowres"):
        for lab in (0, 1):
            sub = pi[(pi.degradation == deg) & (pi.label == lab)].reset_index(drop=True)
            for r in sub.itertuples():
                im = load(r.file)
                f = feats(im, dct=True)
                gray = np.asarray(im.convert("L"), dtype=np.float64)
                deg_rows.append(dict(id=r.id, label=lab, degradation=deg, f=f, phase=phase_profile(gray),
                                     w=im.size[0], h=im.size[1]))
        print(f"degraded {deg} done {time.time() - t0:.0f}s", flush=True)
    # 對照組也放進 deg_rows（degradation=ctrl_clean_png）
    for lab in (0, 1):
        for i, im in enumerate(ctrl_imgs[lab]):
            gray = np.asarray(im.convert("L"), dtype=np.float64)
            deg_rows.append(dict(id=ctrl[lab].id[i], label=lab, degradation="clean_png_ctrl",
                                 f=base_feats[lab][i], phase=phase_profile(gray), w=SZ, h=SZ))

    # ---- 5. lowres 質心分類（前一半 A 訓練、B 留出；最終用全部）
    cls_keys = sorted({c["param"] for c in calib if c["kind"] == "lowres"})
    allv = np.array([lowres_vec(c["f"]) for c in calib if c["kind"] == "lowres"])
    mu, sd = allv.mean(0), allv.std(0) + 1e-6

    def centroids(halves):
        out = {}
        for k in cls_keys:
            v = [lowres_vec(c["f"]) for c in calib if c["kind"] == "lowres" and c["param"] == k and c["half"] in halves]
            out[k] = ((np.mean(v, 0) - mu) / sd)
        return out

    def classify(vec, cen):
        z = (vec - mu) / sd
        return min(cen, key=lambda k: np.sum((z - cen[k]) ** 2))

    cenA = centroids("A")
    cenAll = centroids("AB")
    hold = [(c["param"], classify(lowres_vec(c["f"]), cenA)) for c in calib if c["kind"] == "lowres" and c["half"] == "B"]
    acc_full = np.mean([t == p for t, p in hold])
    acc_k = np.mean([t.split("|")[0] == p.split("|")[0] for t, p in hold])
    acc_up = np.mean([t.split("|")[2] == p.split("|")[2] for t, p in hold])
    acc_down = np.mean([t.split("|")[1] == p.split("|")[1] for t, p in hold])
    acc_k_per = {k: np.mean([t.split("|")[0] == p.split("|")[0] for t, p in hold if t.split("|")[0] == str(k)]) for k in LOW_K}

    # ---- 6. 組出 per-image 結果
    recs = []
    for d in deg_rows:
        f = d["f"]
        rec = dict(id=d["id"], label=d["label"], degradation=d["degradation"], blockiness=f["blockiness"],
                   lap_var=f["lap_var"], hf_ratio=f["hf_ratio"], dup=f["dup"],
                   dct_q=f.get("dct_q", np.nan), dct_ev=f.get("dct_ev", np.nan),
                   blur_sigma_est=blur_sigma(f["logprof"], ref[d["label"]]))
        cl = classify(lowres_vec(f), cenAll)
        rec["lowres_k_est"], rec["lowres_down_est"], rec["lowres_up_est"] = cl.split("|")
        rec["phase7"] = d["phase"][7]
        recs.append(rec)
    res = pd.DataFrame(recs)
    res.to_csv(os.path.join(OUT_DIR, "per_image_metrics.csv"), index=False)

    cal = pd.DataFrame([dict(kind=c["kind"], param=c["param"], label=c["label"], half=c["half"],
                             blockiness=c["f"]["blockiness"], lap_var=c["f"]["lap_var"],
                             hf_ratio=c["f"]["hf_ratio"], dup=c["f"]["dup"],
                             dct_q=c["f"].get("dct_q", np.nan), dct_ev=c["f"].get("dct_ev", np.nan),
                             blur_sigma_est=blur_sigma(c["f"]["logprof"], ref[c["label"]]))
                        for c in calib])
    cal.to_csv(os.path.join(OUT_DIR, "calibration_metrics.csv"), index=False)

    # ---- 7. 彙整表
    S = []
    S.append("# E2 退化參數稽核（dataset/train）\n")
    S.append(f"- 對照組：clean 且 PNG（224x224）圖，每個 label 隨機抽 {N_CTRL} 張（seed {SEED}）；"
             "前 100 張為參考／質心，後 100 張為留出驗證。")
    S.append("- 校準：以 PIL 對對照組套用已知退化（JPEG q、GaussianBlur σ、縮放倍率 x 下/上取樣插值）後量同一批指標。")
    S.append("- 未讀取 dataset/submission。\n")

    S.append("## 1. 格式／尺寸／色彩模式（全量 36000，各 degradation × label × 格式）\n")
    S.append(md(t1[["degradation", "label", "fmt", "n", "mode", "short_edge_min", "short_edge_median",
                    "short_edge_max", "square_ratio", "top10_sizes", "jpeg_q_dist"]], 3))

    # 2. jpeg
    S.append("\n## 2. jpeg 退化\n")
    S.append("退化樣本皆為 PNG（非 JPEG 檔），故無量化表可讀；改用 blockiness 與 DCT 量化週期反推 quality。"
             "「clean JPEG 檔」的 quality 為 data_audit 以量化表反推（見表 1 jpeg_q_dist，全為 96）。\n")
    jc = cal[cal.kind == "jpeg"]
    rows = []
    for q in JPEG_Q:
        g = jc[jc.param == q]
        rows.append(dict(true_q=q, blk_p10=g.blockiness.quantile(.1), blk_med=g.blockiness.median(),
                         blk_p90=g.blockiness.quantile(.9), dctq_p25=g.dct_q.quantile(.25),
                         dctq_med=g.dct_q.median(), dctq_p75=g.dct_q.quantile(.75),
                         dctq_valid=g.dct_q.notna().mean(), evid_med=g.dct_ev.median()))
    cc = cal[cal.kind == "clean"]
    rows.append(dict(true_q="clean(未壓縮)", blk_p10=cc.blockiness.quantile(.1), blk_med=cc.blockiness.median(),
                     blk_p90=cc.blockiness.quantile(.9), dctq_p25=np.nan, dctq_med=np.nan, dctq_p75=np.nan,
                     dctq_valid=np.nan, evid_med=np.nan))
    cj = pd.DataFrame(rows)
    cj.to_csv(os.path.join(OUT_DIR, "jpeg_calibration.csv"), index=False)
    S.append("### 2a. 校準表（對照組以已知 q 重壓；列為 q=true_q 的統計）\n")
    S.append(md(cj))
    # 準確度
    err = (jc.dct_q - jc.param.astype(float))
    S.append(f"\nDCT 反推在校準集的誤差（est-true）：median {err.median():.1f}，|err| median {err.abs().median():.1f}，"
             f"|err|<=5 比例 {(err.abs() <= 5).mean():.2%}（有效估計率 {jc.dct_q.notna().mean():.2%}）。\n")
    S.append("### 2b. 退化 jpeg 樣本 vs 對照（label 0/1）\n")
    rows = []
    for deg in ("jpeg", "clean_png_ctrl"):
        for lab in (0, 1):
            g = res[(res.degradation == deg) & (res.label == lab)]
            b = quant(g.blockiness)
            d = quant(g.dct_q)
            rows.append(dict(group=deg, label=lab, n=len(g), blk_p05=b[0], blk_p25=b[1], blk_med=b[2],
                             blk_p75=b[3], blk_p95=b[4], dctq_p05=d[0], dctq_p25=d[1], dctq_med=d[2],
                             dctq_p75=d[3], dctq_p95=d[4], dctq_valid=g.dct_q.notna().mean(),
                             evid_med=g.dct_ev.median()))
    tj = pd.DataFrame(rows)
    tj.to_csv(os.path.join(OUT_DIR, "jpeg_degraded_stats.csv"), index=False)
    S.append(md(tj))
    S.append("\n退化 jpeg 的 DCT 反推 quality 直方圖（每 10 一格；label 0 / 1）：\n")
    bins = list(range(0, 101, 10))
    hrows = []
    for lab in (0, 1):
        g = res[(res.degradation == "jpeg") & (res.label == lab)].dct_q.dropna()
        h, _ = np.histogram(g, bins=bins)
        hrows.append(dict(label=lab, n_valid=len(g), **{f"{bins[i]}-{bins[i + 1]}": int(h[i]) for i in range(len(h))}))
    S.append(md(pd.DataFrame(hrows)))
    ph = np.array([d["phase"] for d in deg_rows if d["degradation"] == "jpeg"]).mean(0)
    phc = np.array([d["phase"] for d in deg_rows if d["degradation"] == "clean_png_ctrl"]).mean(0)
    S.append("\n8 像素邊界相位輪廓（相鄰欄差的平均，相位 p=k%8，p=7 為區塊邊界；已正規化為平均 1）：\n")
    S.append(md(pd.DataFrame([dict(group="jpeg 退化", **{f"p{i}": ph[i] for i in range(8)}),
                              dict(group="clean PNG 對照", **{f"p{i}": phc[i] for i in range(8)})])))

    # 3. blur
    S.append("\n## 3. blur 退化\n")
    bc = cal[cal.kind == "blur"]
    rows = []
    ccm = cc.lap_var.median()
    for s in BLUR_S:
        g = bc[bc.param == s]
        rows.append(dict(true_sigma=s, lap_var_med=g.lap_var.median(), lap_ratio_to_clean=g.lap_var.median() / ccm,
                         hf_ratio_med=g.hf_ratio.median(), sigma_est_p25=g.blur_sigma_est.quantile(.25),
                         sigma_est_med=g.blur_sigma_est.median(), sigma_est_p75=g.blur_sigma_est.quantile(.75)))
    ccB = cc[cc.half == "B"]
    rows.append(dict(true_sigma="0(clean，B 半)", lap_var_med=ccB.lap_var.median(), lap_ratio_to_clean=ccB.lap_var.median() / ccm,
                     hf_ratio_med=ccB.hf_ratio.median(), sigma_est_p25=ccB.blur_sigma_est.quantile(.25),
                     sigma_est_med=ccB.blur_sigma_est.median(), sigma_est_p75=ccB.blur_sigma_est.quantile(.75)))
    cb = pd.DataFrame(rows)
    cb.to_csv(os.path.join(OUT_DIR, "blur_calibration.csv"), index=False)
    S.append("### 3a. 校準表（對照組以已知 σ 模糊；σ_est 以相對 clean 平均頻譜的高斯衰減迴歸估計；校準列含 A+B 半，clean 列僅 B 半以避開參考集）\n")
    S.append(md(cb))
    S.append("\n### 3b. 退化 blur 樣本 vs 對照\n")
    rows = []
    for deg in ("blur", "clean_png_ctrl"):
        for lab in (0, 1):
            g = res[(res.degradation == deg) & (res.label == lab)]
            if deg == "clean_png_ctrl":
                g = g.iloc[half:]  # 只用 B 半（與參考集不重疊）
            ls = quant(g.lap_var)
            hs = quant(g.hf_ratio)
            ss = quant(g.blur_sigma_est)
            rows.append(dict(group=deg, label=lab, n=len(g), lap_p05=ls[0], lap_med=ls[2], lap_p95=ls[4],
                             hf_p05=hs[0], hf_med=hs[2], hf_p95=hs[4],
                             sig_p05=ss[0], sig_p25=ss[1], sig_med=ss[2], sig_p75=ss[3], sig_p95=ss[4]))
    tb = pd.DataFrame(rows)
    tb.to_csv(os.path.join(OUT_DIR, "blur_degraded_stats.csv"), index=False)
    S.append(md(tb))
    S.append("\nblur σ_est 直方圖（退化樣本；各 0.5 一格）：\n")
    sb = [0, .25, .5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 10]
    hrows = []
    for lab in (0, 1):
        g = res[(res.degradation == "blur") & (res.label == lab)].blur_sigma_est
        h, _ = np.histogram(g, bins=sb)
        hrows.append(dict(label=lab, **{f"{sb[i]}-{sb[i + 1]}": int(h[i]) for i in range(len(h))}))
    S.append(md(pd.DataFrame(hrows)))

    # 4. lowres
    S.append("\n## 4. lowres 退化\n")
    lw = pi[pi.degradation == "lowres"]
    S.append(f"退化樣本尺寸：{top(lw.width.astype(str) + 'x' + lw.height.astype(str))}（全為 224x224，與 clean PNG 相同）。"
             "因此不是「直接變小」，而是縮小後再放大回 224（量測）。\n")
    lc = cal[cal.kind == "lowres"].copy()
    lc[["k", "down", "up"]] = lc.param.str.split("|", expand=True)
    rows = []
    for k in LOW_K:
        for um in UP_M:
            g = lc[(lc.k == str(k)) & (lc.up == um)]
            rows.append(dict(k=k, up=um, hf_ratio_med=g.hf_ratio.median(), lap_ratio_to_clean=g.lap_var.median() / ccm,
                             dup_med=g.dup.median(), blk_med=g.blockiness.median()))
    cl = pd.DataFrame(rows)
    cl.to_csv(os.path.join(OUT_DIR, "lowres_calibration.csv"), index=False)
    S.append("### 4a. 校準表（各 k × 上取樣插值，下取樣插值五種合併取中位數）\n")
    S.append(md(cl))
    S.append("\n### 4b. 退化 lowres 樣本指標 vs 對照\n")
    rows = []
    for deg in ("lowres", "clean_png_ctrl"):
        for lab in (0, 1):
            g = res[(res.degradation == deg) & (res.label == lab)]
            hs = quant(g.hf_ratio)
            ls = quant(g.lap_var)
            rows.append(dict(group=deg, label=lab, n=len(g), hf_p05=hs[0], hf_p25=hs[1], hf_med=hs[2], hf_p75=hs[3],
                             hf_p95=hs[4], lap_med=ls[2], dup_med=g.dup.median()))
    tl = pd.DataFrame(rows)
    tl.to_csv(os.path.join(OUT_DIR, "lowres_degraded_stats.csv"), index=False)
    S.append(md(tl, 4))
    S.append(f"\n### 4c. 質心分類（60 類：k∈{{2,3,4}} × 下取樣 5 種 × 上取樣 4 種；特徵＝頻帶能量分率對數＋重複像素率）\n")
    S.append(f"留出驗證（校準 B 半，質心由 A 半）：完整類別準確率 {acc_full:.2%}；k 正確 {acc_k:.2%}"
             f"（k=2: {acc_k_per[2]:.2%}、k=3: {acc_k_per[3]:.2%}、k=4: {acc_k_per[4]:.2%}）；"
             f"上取樣插值正確 {acc_up:.2%}；下取樣插值正確 {acc_down:.2%}（隨機基準：k 33%、up 25%、down 20%）。\n")
    rows = []
    lres = res[res.degradation == "lowres"]
    for lab in (0, 1):
        g = lres[lres.label == lab]
        rows.append(dict(label=lab, n=len(g), k_dist=dist(g.lowres_k_est), up_dist=dist(g.lowres_up_est),
                         down_dist=dist(g.lowres_down_est)))
    ck = pd.DataFrame(rows)
    ck.to_csv(os.path.join(OUT_DIR, "lowres_classification.csv"), index=False)
    S.append(md(ck))
    ctr = res[res.degradation == "clean_png_ctrl"]
    S.append(f"\n對照（clean PNG 抽樣）被分到各 k 的分佈：{dist(ctr.lowres_k_est)}；上取樣：{dist(ctr.lowres_up_est)}"
             "（對照組並非 lowres，此列僅顯示分類器對未退化圖的偏差基準）。\n")

    # 5. 平衡
    S.append("\n## 5. 退化樣本在 label 之間的平衡\n")
    ct = pd.crosstab(pi.degradation, pi.label)
    rows = []
    for deg in ["clean", "jpeg", "blur", "lowres"]:
        n0, n1 = int(ct.loc[deg, 0]), int(ct.loc[deg, 1])
        p = n1 / (n0 + n1)
        z = (n1 - (n0 + n1) / 2) / math.sqrt((n0 + n1) / 4)
        rows.append(dict(degradation=deg, n_label0=n0, n_label1=n1, frac_label1=p,
                         z_vs_50pct=z, p_two_sided=math.erfc(abs(z) / math.sqrt(2))))
    bal = pd.DataFrame(rows)
    bal.to_csv(os.path.join(OUT_DIR, "label_balance.csv"), index=False)
    S.append(md(bal))
    png = pi[pi.fmt == "png"]
    ct2 = pd.crosstab(png.degradation, png.label)
    S.append("\nPNG 檔（224x224）各 degradation × label 張數：\n")
    S.append(md(ct2.reset_index()))
    fm = pd.crosstab(pi.fmt, pi.label)
    S.append("\n檔案格式 × label 張數（clean JPEG 為原圖大尺寸、PNG 皆 224x224）：\n")
    S.append(md(fm.reset_index()))
    # 長寬尺寸 × label 是否可當捷徑（clean JPEG）
    cj_ = pi[(pi.degradation == "clean") & (pi.fmt == "jpeg")]
    S.append("\n補充：clean JPEG 的短邊分佈 label 0 vs 1（既有捷徑風險，非本任務退化）："
             f"label 0 短邊 median {np.minimum(cj_[cj_.label == 0].width, cj_[cj_.label == 0].height).median():.0f}，"
             f"label 1 短邊 median {np.minimum(cj_[cj_.label == 1].width, cj_[cj_.label == 1].height).median():.0f}。\n")

    S.append(f"\n---\n執行耗時：{time.time() - t0:.0f} 秒\n")
    with open(os.path.join(OUT_DIR, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(S) + "\n")
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
