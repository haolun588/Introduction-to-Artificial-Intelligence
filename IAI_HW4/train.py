"""HW4 訓練腳本：自寫小型 ResNet（DetectorNet），從隨機初始化訓練 AI 生成圖偵測器。

只讀 splits/split_seed42_val15.csv 指向的 dataset/train/ 影像；不碰 dataset/ 的測試資料。
inference.py 會從本檔 import DetectorNet 與驗證轉換。
"""
import argparse
import csv
import functools
import json
import math
import os
import random
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.dirname(os.path.abspath(__file__))
SPLIT_CSV = os.path.join("splits", "split_seed42_val15.csv")
TRAIN_DIR = os.path.join(ROOT, "dataset", "train")
IMG_SIZE = 224
EXTS = (".jpeg", ".jpg", ".png")
GROUPS = ["overall", "clean", "jpeg", "blur", "lowres", "clean_png"]


# ----------------------------------------------------------------------------
# 前處理（所有圖轉 RGB），由 --preproc 選擇：
#   crop（預設，E1/E2）：短邊 < 224 才等比 bicubic 放大，否則不縮放，直接裁切 224
#   resize（E2b）：短邊不論大小一律等比 bicubic 縮放到恰為 224，再裁切 224
# 轉換輸出 uint8 CHW tensor，正規化在 GPU 上以 normalize_batch 完成（數學上等同 ToTensor+Normalize）
# ----------------------------------------------------------------------------
def _to_rgb_min224(img):
    img = img.convert("RGB")
    w, h = img.size
    m = min(w, h)
    if m < IMG_SIZE:
        s = IMG_SIZE / m
        nw, nh = max(IMG_SIZE, int(round(w * s))), max(IMG_SIZE, int(round(h * s)))
        img = img.resize((nw, nh), Image.BICUBIC)
    return img


def _to_rgb_short224(img):
    """轉 RGB，短邊一律等比縮放到 224（bicubic；縮小時 PIL 會做抗鋸齒）；短邊已為 224 則不縮放。"""
    img = img.convert("RGB")
    w, h = img.size
    m = min(w, h)
    if m != IMG_SIZE:
        s = IMG_SIZE / m
        nw, nh = max(IMG_SIZE, int(round(w * s))), max(IMG_SIZE, int(round(h * s)))
        img = img.resize((nw, nh), Image.BICUBIC)
    return img


def _prep(img, preproc):
    if preproc == "crop":
        return _to_rgb_min224(img)
    if preproc == "resize":
        return _to_rgb_short224(img)
    raise ValueError(f"未知的 preproc：{preproc}")


def _to_tensor_uint8(img):
    arr = np.asarray(img, dtype=np.uint8)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()


def val_transform(img, preproc="crop"):
    """驗證／推論：依 preproc 轉 RGB 並縮放（crop：必要時放大；resize：短邊縮放到 224），中心裁切 224，無隨機性。回傳 uint8 3x224x224。"""
    img = _prep(img, preproc)
    w, h = img.size
    left, top = (w - IMG_SIZE) // 2, (h - IMG_SIZE) // 2
    img = img.crop((left, top, left + IMG_SIZE, top + IMG_SIZE))
    return _to_tensor_uint8(img)


DEGRADE_PARAMS = dict(
    p_jpeg=1 / 6, jpeg_quality=(75, 95),
    p_blur=1 / 6, blur_sigma=(0.5, 1.5),
    p_lowres=1 / 6, lowres_p_k2=0.6, lowres_k_range=(2.0, 4.0),
    lowres_down=["BOX", "BILINEAR", "BICUBIC", "LANCZOS"], lowres_up=["BILINEAR", "BICUBIC"],
    p_none=1 / 2,
)


class RandomDegradation:
    """對 PIL 影像隨機套用至多一種退化（JPEG／高斯模糊／低解析度），模擬作業的 jpeg／blur／lowres 子集。
    使用 python random 模組（DataLoader worker 由 worker_init_fn 依 seed 設定）。"""

    def __init__(self, params=DEGRADE_PARAMS):
        self.p = params
        self.down = [getattr(Image, n) for n in params["lowres_down"]]
        self.up = [getattr(Image, n) for n in params["lowres_up"]]

    def __call__(self, img):
        import io
        from PIL import ImageFilter
        p = self.p
        r = random.random()
        if r < p["p_jpeg"]:
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=random.randint(*p["jpeg_quality"]))
            buf.seek(0)
            with Image.open(buf) as im:
                return im.convert("RGB")
        r -= p["p_jpeg"]
        if r < p["p_blur"]:
            return img.filter(ImageFilter.GaussianBlur(radius=random.uniform(*p["blur_sigma"])))
        r -= p["p_blur"]
        if r < p["p_lowres"]:
            k = 2.0 if random.random() < p["lowres_p_k2"] else random.uniform(*p["lowres_k_range"])
            w, h = img.size
            small = max(1, round(w / k))
            img = img.resize((small, small), random.choice(self.down))
            return img.resize((w, h), random.choice(self.up))
        return img


def train_transform(img, degrade=None, preproc="crop"):
    """訓練：依 preproc 轉 RGB 並縮放（crop：必要時放大；resize：短邊縮放到 224）、隨機裁切 224（不縮放）、水平翻轉 p=0.5、隨機灰階 p=0.1（仍 3 通道）。
    degrade 不為 None 時，在上述之後、轉 tensor 之前套用（預設關閉，RNG 消耗與舊版相同）。"""
    img = _prep(img, preproc)
    w, h = img.size
    left = np.random.randint(0, w - IMG_SIZE + 1)
    top = np.random.randint(0, h - IMG_SIZE + 1)
    img = img.crop((left, top, left + IMG_SIZE, top + IMG_SIZE))
    if np.random.rand() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if np.random.rand() < 0.1:
        img = img.convert("L").convert("RGB")
    if degrade is not None:
        img = degrade(img)
    return _to_tensor_uint8(img)


def normalize_batch(x_uint8, mean, std):
    """uint8 (B,3,H,W)（已在 GPU）-> 正規化後 float。mean/std 為長度 3 的 list。"""
    x = x_uint8.float().div_(255.0)
    m = torch.tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - m) / s


class TrainImageDataset(Dataset):
    def __init__(self, df, name_map, transform):
        self.ids = df["id"].tolist()
        self.labels = df["label"].astype(np.float32).tolist()
        self.name_map = name_map
        self.transform = transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        path = os.path.join(TRAIN_DIR, self.name_map[self.ids[i]])
        with Image.open(path) as im:
            x = self.transform(im)  # 不使用 draft 等降解析解碼捷徑
        return x, torch.tensor(self.labels[i], dtype=torch.float32), i


def build_name_map():
    name_map = {}
    for fn in os.listdir(TRAIN_DIR):
        stem, ext = os.path.splitext(fn)
        if ext.lower() in EXTS:
            name_map[stem] = fn
    return name_map


# ----------------------------------------------------------------------------
# 模型
# ----------------------------------------------------------------------------
class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.shortcut = None
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        sc = x if self.shortcut is None else self.shortcut(x)
        return F.relu(out + sc, inplace=True)


class DetectorNet(nn.Module):
    """自寫小型 ResNet：stem stride 1、無 max-pool；4 stage（32/64/128/256，stride 1/2/2/2，每 stage 2 個 BasicBlock）。

    input_mode："rgb"（預設）直接輸入；"npr" 先取 NPR 殘差 x - nearest_up(x[::2, ::2])。
    NPR 概念取自 Tan et al., "Rethinking the Up-Sampling Operations in CNN-based Generative Network for
    Generalizable Deepfake Detection"（CVPR 2024），依概念自行實作，未使用原作者程式碼或權重；不新增可學參數。
    """

    def __init__(self, channels=(32, 64, 128, 256), strides=(1, 2, 2, 2), blocks_per_stage=2, input_mode="rgb"):
        super().__init__()
        if input_mode not in ("rgb", "npr"):
            raise ValueError(f"未知的 input_mode：{input_mode}")
        self.input_mode = input_mode
        self.stem = nn.Sequential(nn.Conv2d(3, channels[0], 3, 1, 1, bias=False), nn.BatchNorm2d(channels[0]),
                                  nn.ReLU(inplace=True))
        layers, cin = [], channels[0]
        for c, s in zip(channels, strides):
            for b in range(blocks_per_stage):
                layers.append(BasicBlock(cin, c, s if b == 0 else 1))
                cin = c
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(channels[-1], 1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        if self.input_mode == "npr":
            if x.shape[-2] % 2 or x.shape[-1] % 2:
                raise ValueError(f"npr 模式需要偶數 H、W，收到 {tuple(x.shape[-2:])}")
            # 殘差對正規化的平移不變，僅差每通道縮放，由 stem 的 BN 吸收
            x = x - F.interpolate(x[:, :, ::2, ::2], scale_factor=2, mode="nearest")
        x = self.layers(self.stem(x))
        x = x.mean(dim=(2, 3))
        return self.fc(x).squeeze(1)


class ModelEMA:
    """參數與 BN 浮點 buffer（running_mean/var）做指數移動平均；非浮點 buffer（num_batches_tracked）直接複製。"""

    def __init__(self, model, decay):
        import copy
        self.module = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for pe, pm in zip(self.module.parameters(), model.parameters()):
            pe.mul_(self.decay).add_(pm.detach(), alpha=1.0 - self.decay)
        for be, bm in zip(self.module.buffers(), model.buffers()):
            if be.dtype.is_floating_point:
                be.mul_(self.decay).add_(bm.detach(), alpha=1.0 - self.decay)
            else:
                be.copy_(bm)


# ----------------------------------------------------------------------------
# 工具
# ----------------------------------------------------------------------------
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init_fn(worker_id):
    # initial_seed 由 DataLoader 的固定 generator 決定（每個 epoch 不同但可重現）
    s = torch.initial_seed() % (2 ** 32)
    np.random.seed(s)
    random.seed(s)


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


class Logger:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def compute_norm(df_train, name_map, seed, n=3000, num_workers=8, preproc="crop"):
    sub = df_train.sample(n=min(n, len(df_train)), random_state=seed).sort_values("id")
    ds = TrainImageDataset(sub, name_map, functools.partial(val_transform, preproc=preproc))
    dl = DataLoader(ds, batch_size=100, shuffle=False, num_workers=num_workers)
    s = torch.zeros(3, dtype=torch.float64)
    s2 = torch.zeros(3, dtype=torch.float64)
    cnt = 0
    for x, _, _ in dl:
        x = x.double() / 255.0
        s += x.sum(dim=(0, 2, 3))
        s2 += (x * x).sum(dim=(0, 2, 3))
        cnt += x.shape[0] * x.shape[2] * x.shape[3]
    mean = s / cnt
    std = (s2 / cnt - mean ** 2).sqrt()
    return mean.tolist(), std.tolist()


def group_masks(df_val):
    deg, fmt = df_val["degradation"].values, df_val["fmt"].values
    return {
        "overall": np.ones(len(df_val), dtype=bool),
        "clean": deg == "clean",
        "jpeg": deg == "jpeg",
        "blur": deg == "blur",
        "lowres": deg == "lowres",
        "clean_png": (deg == "clean") & (fmt == "png"),
    }


@torch.no_grad()
def evaluate(model, loader, mean, std, device, limit):
    model.eval()
    probs = np.full(len(loader.dataset), np.nan, dtype=np.float64)
    for bi, (x, y, idx) in enumerate(loader):
        if limit and bi >= limit:
            break
        x = normalize_batch(x.to(device, non_blocking=True), mean, std)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        probs[idx.numpy()] = torch.sigmoid(logits.float()).cpu().numpy()
    return probs


def subset_acc(probs, labels, masks):
    out = {}
    valid = ~np.isnan(probs)
    for g, m in masks.items():
        mm = m & valid
        n = int(mm.sum())
        acc = float(((probs[mm] >= 0.5).astype(np.int64) == labels[mm]).mean()) if n else float("nan")
        out[g] = (acc, n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=float, default=2)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--degrade-aug", action="store_true", help="訓練時隨機套用 JPEG／模糊／低解析度退化（預設關閉）")
    ap.add_argument("--preproc", choices=["crop", "resize"], default="crop",
                    help="crop：短邊<224 才放大再裁切（預設）；resize：短邊一律縮放到 224 再裁切")
    ap.add_argument("--input-mode", choices=["rgb", "npr"], default="rgb",
                    help="rgb：直接輸入（預設）；npr：輸入 NPR 殘差 x - nearest_up(x[::2, ::2])（Tan et al., CVPR 2024 概念，自行實作）")
    ap.add_argument("--limit-train-batches", type=int, default=0)
    ap.add_argument("--limit-val-batches", type=int, default=0)
    args = ap.parse_args()

    out_dir = os.path.join(ROOT, "outputs", args.run_id)
    if os.path.exists(out_dir):
        sys.exit(f"錯誤：{out_dir} 已存在，不覆寫。請換一個 --run-id。")
    os.makedirs(out_dir)
    log = Logger(os.path.join(out_dir, "train.log"))

    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True  # 非完全確定性（cuDNN 演算法選擇可能隨執行而異）
    device = torch.device("cuda")

    config = dict(vars(args))
    config.update(torch_version=str(torch.__version__), split_csv=SPLIT_CSV, git_commit=git_hash(), img_size=IMG_SIZE,
                  cudnn_benchmark=True, deterministic=False,
                  note="cudnn.benchmark=True，非完全確定性；EMA 對參數與 BN 浮點 buffer（running_mean/var）做指數平均，num_batches_tracked 直接複製")
    if args.degrade_aug:
        config["degrade_params"] = DEGRADE_PARAMS
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    log("config:", json.dumps(config, ensure_ascii=False))

    df = pd.read_csv(os.path.join(ROOT, SPLIT_CSV), dtype={"id": str})
    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_va = df[df["split"] == "val"].reset_index(drop=True)
    assert not (set(df_tr["id"]) & set(df_va["id"]))
    name_map = build_name_map()
    log(f"train={len(df_tr)} val={len(df_va)}")

    mean, std = compute_norm(df_tr, name_map, args.seed, num_workers=args.num_workers, preproc=args.preproc)
    norm = {"mean": mean, "std": std}
    with open(os.path.join(out_dir, "norm.json"), "w") as f:
        json.dump(norm, f, indent=2)
    log("norm:", norm)

    g = torch.Generator()
    g.manual_seed(args.seed)
    nw = args.num_workers
    kw = dict(num_workers=nw, pin_memory=True, worker_init_fn=worker_init_fn)
    if nw > 0:
        kw.update(persistent_workers=True, prefetch_factor=4)
    tr_tf = functools.partial(train_transform, degrade=RandomDegradation() if args.degrade_aug else None,
                              preproc=args.preproc)
    va_tf = functools.partial(val_transform, preproc=args.preproc)
    tr_loader = DataLoader(TrainImageDataset(df_tr, name_map, tr_tf), batch_size=args.batch_size,
                           shuffle=True, drop_last=True, generator=g, **kw)
    va_loader = DataLoader(TrainImageDataset(df_va, name_map, va_tf), batch_size=args.batch_size * 2,
                           shuffle=False, **kw)
    val_labels = df_va["label"].values.astype(np.int64)
    masks = group_masks(df_va)

    model = DetectorNet(input_mode=args.input_mode).to(device)
    ema = ModelEMA(model, args.ema_decay)
    decay_p = [p for p in model.parameters() if p.ndim > 1]
    no_decay_p = [p for p in model.parameters() if p.ndim <= 1]  # BN 與 bias
    opt = torch.optim.AdamW([{"params": decay_p, "weight_decay": args.weight_decay},
                             {"params": no_decay_p, "weight_decay": 0.0}], lr=args.lr)
    scaler = torch.amp.GradScaler("cuda")
    crit = nn.BCEWithLogitsLoss()

    steps_per_epoch = len(tr_loader)
    if args.limit_train_batches:
        steps_per_epoch = min(steps_per_epoch, args.limit_train_batches)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)
    min_lr = 1e-6

    def lr_at(step):
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        p = min(1.0, p)
        return min_lr + 0.5 * (args.lr - min_lr) * (1 + math.cos(math.pi * p))

    log(f"model params: {sum(p.numel() for p in model.parameters())/1e6:.3f}M, steps/epoch={steps_per_epoch}")
    metrics_path = os.path.join(out_dir, "metrics.csv")
    fields = (["epoch", "train_loss", "train_acc", "lr"] + [f"val_acc_{g}" for g in GROUPS] +
              [f"n_{g}" for g in GROUPS] + ["epoch_sec", "train_sec", "data_wait_sec", "val_sec"])
    with open(metrics_path, "w", newline="") as f:
        csv.writer(f).writerow(fields)

    best_acc, best_epoch, best_res, bad = -1.0, 0, None, 0
    step = 0
    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        loss_sum, correct, seen, wait = 0.0, 0, 0, 0.0
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        t_wait = time.time()
        t_steady, seen_steady, wait_steady = None, 0, 0.0
        for bi, (x, y, _) in enumerate(tr_loader):
            wait += time.time() - t_wait
            if args.limit_train_batches and bi >= args.limit_train_batches:
                break
            lr = lr_at(step)
            for pg in opt.param_groups:
                pg["lr"] = lr
            x = normalize_batch(x.to(device, non_blocking=True), mean, std)
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
            loss = crit(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            ema.update(model)
            step += 1
            loss_sum += loss.item() * y.shape[0]
            correct += int(((logits.detach() > 0).float() == y).sum().item())
            seen += y.shape[0]
            if bi == 4:  # 前 5 個 step 為暖機（worker 啟動、cudnn benchmark），之後計穩態吞吐
                torch.cuda.synchronize()
                t_steady, seen_steady, wait_steady = time.time(), seen, wait
            t_wait = time.time()
        torch.cuda.synchronize()
        train_sec = time.time() - t0
        steady_ips = (seen - seen_steady) / (time.time() - t_steady) if t_steady else float("nan")
        steady_wait = wait - wait_steady
        peak_mb = torch.cuda.max_memory_allocated() / 2 ** 20

        t1 = time.time()
        probs = evaluate(ema.module, va_loader, mean, std, device, args.limit_val_batches)
        val_sec = time.time() - t1
        res = subset_acc(probs, val_labels, masks)
        n_val_seen = int((~np.isnan(probs)).sum())
        epoch_sec = time.time() - t_ep
        row = [epoch, loss_sum / seen, correct / seen, lr] + [res[g][0] for g in GROUPS] + \
              [res[g][1] for g in GROUPS] + [epoch_sec, train_sec, wait, val_sec]
        with open(metrics_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        log(f"epoch {epoch}/{args.epochs} loss={loss_sum/seen:.4f} train_acc={correct/seen:.4f} lr={lr:.2e} "
            f"val_overall={res['overall'][0]:.4f} clean={res['clean'][0]:.4f} clean_png={res['clean_png'][0]:.4f} "
            f"| train {seen/train_sec:.1f} img/s (steady {steady_ips:.1f} img/s, data_wait {wait:.1f}s of {train_sec:.1f}s, steady data_wait {steady_wait:.1f}s), "
            f"val {n_val_seen/val_sec:.1f} img/s, peak_mem {peak_mb:.0f} MiB, epoch {epoch_sec:.1f}s")

        ckpt = {"model": ema.module.state_dict(), "norm": norm, "config": config, "epoch": epoch}
        torch.save({**ckpt, "raw_model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scaler": scaler.state_dict(), "step": step}, os.path.join(out_dir, "last.pth"))
        if res["overall"][0] > best_acc:
            best_acc, best_epoch, best_res, bad = res["overall"][0], epoch, res, 0
            ckpt["val_acc"] = {k: v[0] for k, v in res.items()}
            torch.save(ckpt, os.path.join(out_dir, "best.pth"))
            m = ~np.isnan(probs)
            pd.DataFrame({"id": df_va["id"][m], "label": df_va["label"][m],
                          "degradation": df_va["degradation"][m], "fmt": df_va["fmt"][m],
                          "prob": probs[m]}).to_csv(os.path.join(out_dir, "val_predictions.csv"), index=False)
        else:
            bad += 1
            if bad >= args.patience:
                log(f"early stopping：連續 {args.patience} 個 epoch 無進步")
                break

    log(f"best epoch={best_epoch} val_overall={best_acc:.4f}")
    for gname in GROUPS:
        log(f"  {gname}: acc={best_res[gname][0]:.4f} (n={best_res[gname][1]})")


if __name__ == "__main__":
    main()
