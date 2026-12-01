"""資料稽核：只讀 dataset/train 與 train_labels.csv（不讀 submission）。"""
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image, JpegImagePlugin

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TRAIN_DIR = os.path.join(ROOT, "dataset", "train")
LABELS = os.path.join(ROOT, "dataset", "train_labels.csv")
OUT_DIR = os.path.join(ROOT, "outputs", "data_audit")

# IJG 標準亮度量化表（row-major，與 PIL im.quantization 的自然順序一致）
STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99], dtype=np.float64)


def detect_fmt(path):
    with open(path, "rb") as f:
        head = f.read(8)
    if head[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    return "other"


def jpeg_quality(im):
    q = getattr(im, "quantization", None)
    if not q or 0 not in q:
        return None
    tbl = np.array(q[0], dtype=np.float64)
    if tbl.size != 64:
        return None
    s = float(np.median(tbl / STD_LUMA * 100.0))
    qual = (200 - s) / 2 if s <= 100 else 5000 / s
    return int(round(qual))


def blockiness(gray):
    def one(d):  # d 沿最後一軸；索引 k 代表第 k 與 k+1 欄之間的差
        k = np.arange(d.shape[-1])
        m = (k % 8) == 7
        if not m.any() or m.all():
            return np.nan
        o = d[..., ~m].mean()
        return d[..., m].mean() / o if o > 0 else np.nan

    h = one(np.abs(np.diff(gray, axis=1)))
    v = one(np.abs(np.diff(gray, axis=0)).T)
    vals = [x for x in (h, v) if not np.isnan(x)]
    return float(np.mean(vals)) if vals else np.nan


def process(args):
    i, label, deg, fn = args
    path = os.path.join(TRAIN_DIR, fn)
    rec = dict(id=i, label=label, degradation=deg, ext=os.path.splitext(fn)[1].lower(),
               fmt=detect_fmt(path), file_bytes=os.path.getsize(path),
               jpeg_quality_est=None, subsampling=None)
    with Image.open(path) as im:
        rec["width"], rec["height"] = im.size
        rec["mode"] = im.mode
        if rec["fmt"] == "jpeg":
            rec["jpeg_quality_est"] = jpeg_quality(im)
            try:
                rec["subsampling"] = JpegImagePlugin.get_sampling(im)
            except Exception:
                rec["subsampling"] = None
        gray = np.asarray(im.convert("L"), dtype=np.float32)
    rec["blockiness"] = blockiness(gray)
    return rec


def top5(series):
    n = len(series)
    vc = series.value_counts(dropna=True)
    return ", ".join(f"{k} ({v / n:.1%})" for k, v in vc.head(5).items()) or "-"


def dist(series):
    s = series.dropna()
    if s.empty:
        return "-"
    return ", ".join(f"{k}: {v}" for k, v in s.value_counts().items())


def write_summary(df):
    lines = ["# 資料稽核摘要（dataset/train）", "", f"總列數：{len(df)}"]
    for (label, fmt, deg), g in df.groupby(["label", "fmt", "degradation"]):
        lines.append(f"\n## label={label}, fmt={fmt}, degradation={deg}")
        lines.append(f"- n: {len(g)}")
        lines.append(f"- 尺寸前 5: {top5(g['width'].astype(str) + 'x' + g['height'].astype(str))}")
        lines.append(f"- width min/median/max: {g.width.min()}/{g.width.median():.0f}/{g.width.max()}")
        lines.append(f"- height min/median/max: {g.height.min()}/{g.height.median():.0f}/{g.height.max()}")
        lines.append(f"- mode: {dist(g['mode'])}")
        lines.append(f"- file_bytes median: {g.file_bytes.median():.0f}")
        qs = g["jpeg_quality_est"].dropna()
        lines.append(f"- jpeg_quality_est 前 5: {top5(qs.astype(int)) if len(qs) else '-'}")
        ss = g["subsampling"].dropna()
        lines.append(f"- subsampling: {dist(ss.astype(int)) if len(ss) else '-'}")
        b = g.blockiness.dropna()
        lines.append(f"- blockiness median/p10/p90: {b.median():.4f}/{b.quantile(.1):.4f}/{b.quantile(.9):.4f}")
    with open(os.path.join(OUT_DIR, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    lab = pd.read_csv(LABELS, dtype={"id": str})
    name_map = {}
    for fn in os.listdir(TRAIN_DIR):
        stem, ext = os.path.splitext(fn)
        if ext.lower() in (".jpeg", ".jpg", ".png"):
            name_map[stem] = fn
    tasks = [(r.id, r.label, r.degradation, name_map[r.id]) for r in lab.itertuples()]
    print(f"tasks: {len(tasks)}", flush=True)
    recs = []
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as p:
        for k, r in enumerate(p.imap(process, tasks, chunksize=64), 1):
            recs.append(r)
            if k % 4000 == 0:
                print(f"{k}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
    cols = ["id", "label", "degradation", "ext", "fmt", "width", "height", "mode", "file_bytes",
            "jpeg_quality_est", "subsampling", "blockiness"]
    df = pd.DataFrame(recs)[cols]
    df.to_csv(os.path.join(OUT_DIR, "per_image.csv"), index=False)
    write_summary(df)
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
