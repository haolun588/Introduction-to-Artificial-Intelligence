"""在固定切分的 validation clean 圖上，評估 checkpoint 對合成退化（確定性）的穩健性。只評估，不訓練。

用法：
  IAI_HW4/.venv/Scripts/python.exe IAI_HW4/scripts/eval_degraded_val.py --checkpoint outputs/e1_v0_s42/best.pth --out-dir outputs/e1_v0_s42_degval
"""
import argparse
import io
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from train import (IMG_SIZE, SPLIT_CSV, TRAIN_DIR, DetectorNet, _prep, _to_tensor_uint8,  # noqa: E402
                   build_name_map, normalize_batch)

VERSIONS = ["none", "jpeg85", "blur1", "lowres2"]


def preprocess(img, preproc="crop"):
    """與 val_transform 相同（依 preproc 轉 RGB 並縮放、中心裁切 224），但回傳 PIL。"""
    img = _prep(img, preproc)
    w, h = img.size
    left, top = (w - IMG_SIZE) // 2, (h - IMG_SIZE) // 2
    return img.crop((left, top, left + IMG_SIZE, top + IMG_SIZE))


def degrade(img, version):
    if version == "none":
        return img
    if version == "jpeg85":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        buf.seek(0)
        with Image.open(buf) as im:
            return im.convert("RGB")
    if version == "blur1":
        return img.filter(ImageFilter.GaussianBlur(radius=1.0))
    if version == "lowres2":
        return img.resize((112, 112), Image.BICUBIC).resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
    raise ValueError(version)


class DegDataset(Dataset):
    def __init__(self, df, name_map, preproc="crop"):
        self.ids, self.name_map, self.preproc = df["id"].tolist(), name_map, preproc

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        with Image.open(os.path.join(TRAIN_DIR, self.name_map[self.ids[i]])) as im:
            base = preprocess(im, self.preproc)
        xs = torch.stack([_to_tensor_uint8(degrade(base, v)) for v in VERSIONS])  # (V,3,H,W)
        return xs, i


def acc_stats(pred, labels, mask):
    n = int(mask.sum())
    if n == 0:
        return {"acc": None, "n": 0}
    return {"acc": float((pred[mask] == labels[mask]).mean()), "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args()

    ckpt_path = args.checkpoint if os.path.isabs(args.checkpoint) else os.path.join(ROOT, args.checkpoint)
    out_dir = args.out_dir if os.path.isabs(args.out_dir) else os.path.join(ROOT, args.out_dir)
    jp, mp = os.path.join(out_dir, "degraded_val.json"), os.path.join(out_dir, "degraded_val.md")
    for p in (jp, mp):
        if os.path.exists(p):
            sys.exit(f"錯誤：{p} 已存在，不覆寫。")
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    input_mode = ckpt.get("config", {}).get("input_mode", "rgb")
    model = DetectorNet(input_mode=input_mode).to(device)
    model.load_state_dict(ckpt["model"])  # 與 inference.py 相同：checkpoint 的 "model"（EMA 權重）
    model.eval()
    mean, std = ckpt["norm"]["mean"], ckpt["norm"]["std"]
    preproc = ckpt.get("config", {}).get("preproc", "crop")
    print(f"preproc={preproc}")
    print(f"input_mode={input_mode}")

    df = pd.read_csv(os.path.join(ROOT, SPLIT_CSV), dtype={"id": str})
    df = df[(df["split"] == "val") & (df["degradation"] == "clean")].reset_index(drop=True)
    labels = df["label"].values.astype(np.int64)
    is_png = (df["fmt"].values == "png")
    name_map = build_name_map()
    dl = DataLoader(DegDataset(df, name_map, preproc), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    probs = np.full((len(VERSIONS), len(df)), np.nan)
    with torch.no_grad():
        for xs, idx in dl:
            b = xs.shape[0]
            x = normalize_batch(xs.view(b * len(VERSIONS), *xs.shape[2:]).to(device), mean, std)
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(x)
            else:
                logits = model(x)
            p = torch.sigmoid(logits.float()).cpu().numpy().reshape(b, len(VERSIONS))
            probs[:, idx.numpy()] = p.T

    result = {"checkpoint": args.checkpoint, "preproc": preproc, "input_mode": input_mode, "split_csv": SPLIT_CSV, "n_clean_val": len(df), "versions": {}}
    for vi, v in enumerate(VERSIONS):
        pred = (probs[vi] >= 0.5).astype(np.int64)
        result["versions"][v] = {
            "overall": acc_stats(pred, labels, np.ones(len(df), bool)),
            "label0": acc_stats(pred, labels, labels == 0),
            "label1": acc_stats(pred, labels, labels == 1),
            "png_subset": acc_stats(pred, labels, is_png),
            "jpeg_subset": acc_stats(pred, labels, ~is_png),
            "mean_prob_label1": float(probs[vi][labels == 1].mean()),
        }
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    def cell(d):
        return f"{d['acc']:.4f} (n={d['n']})" if d["n"] else "n/a"

    lines = [f"# degraded val（{args.checkpoint}，preproc={preproc}）", "",
             f"切分：`{SPLIT_CSV}` validation 中 degradation==clean，n={len(df)}。確定性退化：jpeg85＝PIL JPEG q=85；"
             "blur1＝GaussianBlur radius=1.0；lowres2＝BICUBIC 縮到 112 再 BICUBIC 放大到 224。", "",
             "| 版本 | accuracy | label 0 | label 1 | PNG 子集 | JPEG 子集 |", "|---|---|---|---|---|---|"]
    for v in VERSIONS:
        r = result["versions"][v]
        lines.append(f"| {v} | {cell(r['overall'])} | {cell(r['label0'])} | {cell(r['label1'])} | "
                     f"{cell(r['png_subset'])} | {cell(r['jpeg_subset'])} |")
    with open(mp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
