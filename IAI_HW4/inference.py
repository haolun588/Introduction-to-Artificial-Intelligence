"""HW4 推論：讀 checkpoint，對 dataset/submission/<id>.png 產生 id,label。
只做前向推論（model.eval + no_grad），不更新任何參數或 BN 統計。
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from train import DetectorNet, normalize_batch, val_transform

ROOT = os.path.dirname(os.path.abspath(__file__))


class SubmissionDataset(Dataset):
    def __init__(self, ids, img_dir, preproc="crop"):
        self.ids, self.img_dir, self.preproc = ids, img_dir, preproc

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        with Image.open(os.path.join(self.img_dir, self.ids[i] + ".png")) as im:
            return val_transform(im, preproc=self.preproc), i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.join("saved_models", "best_model.pth"))
    ap.add_argument("--output", default="submission_labels.csv")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args()

    ckpt_path = args.checkpoint if os.path.isabs(args.checkpoint) else os.path.join(ROOT, args.checkpoint)
    out_path = args.output if os.path.isabs(args.output) else os.path.join(ROOT, args.output)
    probs_path = os.path.splitext(out_path)[0] + "_probs.csv"
    for p in (out_path, probs_path):
        if os.path.exists(p):
            sys.exit(f"錯誤：{p} 已存在，不覆寫。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    input_mode = ckpt.get("config", {}).get("input_mode", "rgb")
    model = DetectorNet(input_mode=input_mode).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    mean, std = ckpt["norm"]["mean"], ckpt["norm"]["std"]
    preproc = ckpt.get("config", {}).get("preproc", "crop")
    print(f"preproc={preproc}")
    print(f"input_mode={input_mode}")

    ids = pd.read_csv(os.path.join(ROOT, "dataset", "submission_labels.csv"), dtype={"id": str})["id"].tolist()
    dl = DataLoader(SubmissionDataset(ids, os.path.join(ROOT, "dataset", "submission"), preproc), batch_size=args.batch_size,
                    shuffle=False, num_workers=args.num_workers)
    probs = np.zeros(len(ids), dtype=np.float64)
    with torch.no_grad():
        for x, idx in dl:
            x = normalize_batch(x.to(device), mean, std)
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(x)
            else:
                logits = model(x)
            probs[idx.numpy()] = torch.sigmoid(logits.float()).cpu().numpy()

    labels = (probs >= 0.5).astype(int)
    pd.DataFrame({"id": ids, "label": labels}).to_csv(out_path, index=False)
    pd.DataFrame({"id": ids, "label": labels, "prob": probs}).to_csv(probs_path, index=False)
    print(f"已輸出 {out_path}（{len(ids)} 列）與 {probs_path}；label=1 比例 {labels.mean():.4f}")


if __name__ == "__main__":
    main()
