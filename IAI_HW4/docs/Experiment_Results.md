# HW4 實驗總表

Kaggle 分數未知時記為「未知」。驗證 accuracy 需分列整體／clean／jpeg／blur／lowres。

| run_id | 日期 | 假設／主要變因 | val 整體 | clean | jpeg | blur | lowres | Kaggle | 備註 |
|---|---|---|---|---|---|---|---|---|---|

（尚無實驗）

## 待做實驗佇列

依序執行；調整時寫出觸發理由（見 `AGENTS.md` 第 7.3 節）。

狀態：規劃中，全部尚未執行（2026-12-01 擬定）。以下設定皆為推測，未經實驗驗證；前處理已依稽核定案（見 `docs/Preprocessing_Plan.md`）。

### v0 baseline 設定

| 項目 | 設定 | 理由 |
|---|---|---|
| 輸入 | 所有圖轉 RGB；短邊 < 224 先等比放大到 224；訓練隨機裁切 224×224、不縮放；驗證／推論中心裁切 224 | 統一尺寸消除尺寸／長寬比捷徑，且不縮放以保留高頻痕跡 |
| 架構 | 自寫小型 ResNet（約 4 stage，通道 32→256），stem stride 1、無 max-pool，結尾全域平均池化 | 保留早期層的局部像素級紋理；GAP 彙整整張圖的局部證據 |
| 損失 | `BCEWithLogitsLoss`，單一 logit | 二元分類 |
| 優化器 | AdamW，lr 1e-3，weight_decay 0.05 | 講義 L5 建議 AdamW（範例 wd=0.01）；從頭訓練略加大 wd，可列為消融項 |
| 排程 | 2 epoch 線性 warmup → cosine 至 1e-6 | 從頭訓練＋BN 較穩；講義 L5 CosineAnnealingLR |
| 長度 | 30 epoch；early stopping patience 8 | 3.6 萬張的量級 |
| Batch／精度 | 32–64，AMP | RTX 3050 4 GB |
| 其他 | 權重 EMA（0.999）、梯度裁切 1.0、固定 seed | 穩定驗證分數；可重現 |
| 選 checkpoint | val 整體 accuracy；同時記錄 clean／jpeg／blur／lowres，另外回報 clean-PNG 子集 | AGENTS.md 第 2 節 |
| 增強 | 水平翻轉＋隨機灰階 p=0.1（兩類都做，抵消灰階捷徑）；不用顏色抖動、MixUp、CutMix | 前者可能破壞色彩／紋理線索；後者混合真假痕跡，效果不明，留待後測 |

### 實驗順序（一次只改一個變因）

| # | run 名稱（暫定） | 主要變因 | 假設／預期 | 對照組 |
|---|---|---|---|---|
| E1 | v0 ×2 seed | 無（baseline） | 量測 seed 雜訊（AGENTS.md 7.2） | — |
| E2 | v0 + 退化增強 | 隨機 JPEG 再壓縮（品質 60–100）、高斯模糊（σ 0–2）、下採樣再放大，各約 10–20% 機率；參考 Wang et al. 2020（CNNSpot）Blur+JPEG 增強 | jpeg／blur／lowres 子集與 Kaggle 上升，clean 可能小降 | E1 |
| E2b | v0 前處理 (B) | 短邊縮放至 224 再裁切 | 檢驗縮放是否抹掉有用高頻；對照 clean-PNG 子集與 Kaggle | E1 |
| E3 | + NPR 輸入分支 | 輸入改為 `x - upsample(downsample(x))` 或與原圖並聯；概念取自 Tan et al. CVPR 2024，自行實作並於 README 註明 | 生成器上採樣留下共通痕跡，有助未見生成器；validation 未必反映，需看 Kaggle | E2 或 E2' 中採用者 |
| E4 | + 推論 TTA | 多裁切＋翻轉取平均（不更新參數，合規） | 小幅穩定增益 | 最佳單模 |
| E5 | 集成 | 不同 seed／fold 模型平均（沿用 HW3 經驗） | 穩定增益 | 最佳單模＋TTA |

E2' 已移除：稽核確認兩類 JPEG 品質皆為 96，無壓縮捷徑。

備選消融（有觸發條件才做）：weight_decay 0.01 vs 0.05、分類頭 dropout、MixUp／CutMix。

## 每輪檢討

每輪實驗結束後依 `AGENTS.md` 第 7.4 節格式新增一筆，新的放在最上面。

（尚無紀錄）
