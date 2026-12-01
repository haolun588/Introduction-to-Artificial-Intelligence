"""固定切分：label x degradation x fmt 分層，確定性產生。只依賴 numpy/pandas/標準庫。"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXTS = (".jpeg", ".jpg", ".png")


def _detect_fmt(path):
    with open(path, "rb") as f:
        head = f.read(8)
    if head[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    return "other"


def make_split(labels_csv_path, train_dir, seed=42, val_frac=0.15):
    df = pd.read_csv(labels_csv_path, dtype={"id": str})
    name_map = {}
    for fn in os.listdir(train_dir):
        stem, ext = os.path.splitext(fn)
        if ext.lower() in EXTS:
            name_map[stem] = fn
    missing = [i for i in df["id"] if i not in name_map]
    if missing:
        raise FileNotFoundError(f"{len(missing)} ids 找不到對應檔案，例如 {missing[:3]}")
    df["fmt"] = [_detect_fmt(os.path.join(train_dir, name_map[i])) for i in df["id"]]
    df = df[["id", "label", "degradation", "fmt"]].sort_values("id", kind="stable").reset_index(drop=True)

    rng = np.random.default_rng(seed)
    val_ids = set()
    for key in sorted(df.groupby(["label", "degradation", "fmt"]).groups.keys()):
        sub = df[(df["label"] == key[0]) & (df["degradation"] == key[1]) & (df["fmt"] == key[2])]
        ids = sub["id"].tolist()  # 已依 id 排序
        perm = rng.permutation(len(ids))
        n_val = int(round(len(ids) * val_frac))
        val_ids.update(ids[j] for j in perm[:n_val])
    df["split"] = np.where(df["id"].isin(val_ids), "val", "train")
    return df


if __name__ == "__main__":
    labels = os.path.join(ROOT, "dataset", "train_labels.csv")
    train_dir = os.path.join(ROOT, "dataset", "train")
    out = os.path.join(ROOT, "splits", "split_seed42_val15.csv")
    a = make_split(labels, train_dir)
    b = make_split(labels, train_dir)
    print("(a) 連續兩次結果完全相同:", a.equals(b))
    tr, va = set(a[a.split == "train"]["id"]), set(a[a.split == "val"]["id"])
    print("(b) train/val 交集數:", len(tr & va), "| 聯集:", len(tr | va), "| 總列數:", len(a),
          "| id 重複數:", int(a["id"].duplicated().sum()))
    print("(c) 各層 train/val 數量:")
    t = a.groupby(["label", "degradation", "fmt", "split"]).size().unstack(fill_value=0)
    print(t.to_string())
    if os.path.exists(out):
        old = pd.read_csv(out, dtype={"id": str})
        print("檔案已存在，不覆寫；與重新產生結果一致:", old.equals(a))
    else:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        a.to_csv(out, index=False)
        print("已寫入", out)
