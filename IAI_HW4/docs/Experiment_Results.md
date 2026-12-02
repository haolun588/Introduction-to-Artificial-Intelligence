# HW4 實驗總表

Kaggle 分數未知時記為「未知」。驗證 accuracy 需分列整體／clean／jpeg／blur／lowres。

| run_id | 日期 | 假設／主要變因 | val 整體 | clean | jpeg | blur | lowres | Kaggle | 備註 |
|---|---|---|---|---|---|---|---|---|---|
| e1_v0_s42 | 2026-12-02 | v0 baseline（seed 42），best epoch 24/30 | 0.9798 | 0.9868 | 0.750 | 0.817 | 0.767 | 0.7903 | clean_png 0.9667（n=420）；測試預測 label=1 比例 0.428；2026-12-02 使用者上傳 `outputs/e1_v0_s42/submission_labels.csv` |
| e1_v0_s43 | 2026-12-02 | v0 baseline（seed 43），best epoch 30/30 | 0.9807 | 0.9874 | 0.800 | 0.867 | 0.700 | 未知 | clean_png 0.9643（n=420）；測試預測 label=1 比例 0.424 |

n：整體 5,400／clean 5,220／jpeg 60／blur 60／lowres 60。產物 `outputs/e1_v0_s4{2,3}/`，commit 352e808。

## 待做實驗佇列

依序執行；調整時寫出觸發理由（見 `AGENTS.md` 第 7.3 節）。

狀態：E1 已完成（2026-12-02）；其餘尚未執行。以下設定皆為推測，未經實驗驗證；前處理已依稽核定案（見 `docs/Preprocessing_Plan.md`）。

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
| E1 ✅ | v0 ×2 seed | 無（baseline） | 量測 seed 雜訊（AGENTS.md 7.2） | — |
| E2 | v0 + 退化增強 | 隨機 JPEG 再壓縮（品質 60–100）、高斯模糊（σ 0–2）、下採樣再放大，各約 10–20% 機率；參考 Wang et al. 2020（CNNSpot）Blur+JPEG 增強 | jpeg／blur／lowres 子集與 Kaggle 上升，clean 可能小降 | E1 |
| E2b | v0 前處理 (B) | 短邊縮放至 224 再裁切 | 檢驗縮放是否抹掉有用高頻；對照 clean-PNG 子集與 Kaggle | E1 |
| E3 | + NPR 輸入分支 | 輸入改為 `x - upsample(downsample(x))` 或與原圖並聯；概念取自 Tan et al. CVPR 2024，自行實作並於 README 註明 | 生成器上採樣留下共通痕跡，有助未見生成器；validation 未必反映，需看 Kaggle | E2 或 E2' 中採用者 |
| E4 | + 推論 TTA | 多裁切＋翻轉取平均（不更新參數，合規） | 小幅穩定增益 | 最佳單模 |
| E5 | 集成 | 不同 seed／fold 模型平均（沿用 HW3 經驗） | 穩定增益 | 最佳單模＋TTA |

E2' 已移除：稽核確認兩類 JPEG 品質皆為 96，無壓縮捷徑。

備選消融（有觸發條件才做）：weight_decay 0.01 vs 0.05、分類頭 dropout、MixUp／CutMix。

## 每輪檢討

每輪實驗結束後依 `AGENTS.md` 第 7.4 節格式新增一筆，新的放在最上面。

### e1_v0（seeds 42、43；2026-12-02）
- 合規：1–6 通過。證據：`rg "torchvision.models|timm|pretrained|from_pretrained|hub.load" . -g "*.py" -g "!.venv"` 無命中；`rg -n "submission" train.py` 無命中；inference.py 經主會話審查，僅 `model.eval()`＋`torch.no_grad()` 前向推論；兩 run 皆用 `splits/split_seed42_val15.csv`（train 30,600／val 5,400，交集 0），val_predictions 5,400 列且全屬 val；config 存 seed、commit 352e808；測試預測 CSV 各 10,000 列、id 與順序同 `dataset/submission_labels.csv`、無重複、label ∈ {0,1}；未提交 Kaggle／E3。
- 結果（best epoch，s42／s43）：整體 0.9798／0.9807（n=5,400）；clean 0.9868／0.9874（n=5,220）；clean_png 0.9667／0.9643（n=420）；jpeg 0.750／0.800（n=60）；blur 0.817／0.867（n=60）；lowres 0.767／0.700（n=60）。對照：無（baseline）。雜訊估計（兩 seed 差）：整體 ±0.1pp、clean ±0.1pp、clean_png ±0.3pp、退化子集 ±5–7pp（3–4 張）。兩 seed 機率平均：整體 0.9819、clean 0.9883，增益在雜訊內。
- 假設判定：支持（量測雜訊的目的達成）— 整體雜訊約 0.1pp，退化子集雜訊約 5–7pp，之後退化子集的差值須超過此幅度才可下結論。
- 訓練過程與異常：兩 seed 曲線幾乎一致；第 2 epoch val 皆為 0.50（EMA 起步加 warmup 期間，屬預期），之後穩定上升，約第 24 epoch 起整體持平，train loss 持續下降至約 0.045，未見明顯過擬合；未觸發 early stopping，s43 最佳在最後一個 epoch。每 epoch 約 355–365 秒，單 seed 約 3 小時。無 bug。
- 錯誤分布：clean_png 錯誤偏向真圖誤判為假（真 0.938／假 0.99，n=210／210）；lowres 偏向漏抓假圖（假 0.57–0.67，n=30）；jpeg 兩類皆約 0.73–0.83。
- 泛化風險：val 只含已見生成器。測試集預測 label=1 比例僅 0.42–0.43，且兩 seed 在測試集的 label 一致率僅 0.895（val 上兩 seed 幾乎一致），表示模型在測試集（含 2 個未見生成器與隨機退化）不確定性高；推測未見生成器的假圖較多被判為真（未驗證：測試集真假比例未知）。預期 Kaggle 明顯低於 val。
- 決定：維持 — 本輪不調整：無觸發條件（尚無 Kaggle 分數；單一 seed 或單次 Kaggle 分數不能單獨觸發轉向）。下一個實驗為 E2（退化增強），直接針對最弱的退化子集。建議先上傳 e1_v0_s42 取得第一筆 val↔Kaggle 對照（待使用者授權）。
- 佇列變更：無。
- Kaggle 追記（2026-12-02）：e1_v0_s42 Kaggle 0.7903（使用者上傳，當日第 1 次），val 整體 0.9798，差距約 19pp，屬 7.3 第 3 項「val 與 Kaggle 差距大」的瓶頸。推測主因：測試集三種退化隨機套用，退化比例可能遠高於訓練／驗證的 3.3%；val 三個退化子集平均約 0.78，與 Kaggle 0.79 相近（僅推測，測試集退化比例未知）。另一可能來源為 2 個未見生成器。決定維持：E2（退化增強）直接檢驗第一個推測，順序不變；E2 先以訓練集退化樣本估計退化參數範圍再設計增強。
