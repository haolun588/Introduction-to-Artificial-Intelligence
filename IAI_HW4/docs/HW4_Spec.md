# HW4 作業規格摘要：AI 生成圖片偵測

來源：課程投影片 https://slides.com/tiffanyw-1/ai-hw4/scroll （助教：溫蕙瑄）

## 任務
二元影像分類：0 = 真實圖片（ImageNet），1 = AI 生成圖片。評估指標為 accuracy。

## 資料
- `train/`：36,000 張，真假平衡；假圖來自 Stable Diffusion v1.4 與 ADM；其中 1,200 張有退化（JPEG 壓縮、模糊、低解析度下採樣）。已做前處理以降低非預期偏差。
- `train_labels.csv`：`id`、`label`（0 真／1 假）、`degradation`（clean、jpeg、blur、lowres）。
- `submission/`：10,000 張未標註測試圖；含已見生成器（SD v1.4、ADM）與 **2 個未見生成器**，三種退化隨機套用。
- `submission_labels.csv`：`id`、`label`（必須為 0 或 1）。

## 限制
- 自行設計 CNN 從頭訓練；禁止現成完整模型、預訓練模型、預訓練權重；可參考研究的架構概念。
- 只能用提供的訓練資料切 train／validation；以測試集或其他資料訓練者 0 分。
- 助教無法執行程式者 0 分；偽造預測、抄襲者 0 分並依校規處理。
- 助教寄信詢問後 3 天內未回覆視為放棄申辯。

## 繳交
- Kaggle：https://www.kaggle.com/t/38bb6eef405e4ac98006786927df469c ；以 E3 email 註冊，隊名 = 學號；每帳號每 24 小時 3 次；取截止前最高的有效分數。
- E3：`HW4_{student_id}.zip`，結構：
  - `saved_models/best_model.pth`
  - `train.py`
  - `inference.py`（選用）
  - `submission_labels.csv`（與 Kaggle 提交相同）
  - `README.md`（重現步驟）
  - `requirements.txt`
- 命名錯誤 -10%。

## 時程
- 開始：2026/12/01 16:00
- Kaggle 與 E3 截止：2026/12/21（一）23:59

## 評分（Kaggle accuracy，100%）
| accuracy | 分數 |
|---|---|
| ≥ 84% | 100 |
| ≥ 82% | 90 |
| ≥ 80% | 80 |
| ≥ 75% | 70 |
| < 75% | 0 |

## 助教提示（投影片 Tips 頁原文）

**01 Data Degradation**
- Try applying different types of data augmentation on training data to achieve robustness on degraded samples
- Try different parameters for augmentation to balance the performance between clean and degraded samples.

**02 Cross-generator Robustness**
- Generators usually have their own pattern (certain RGB distribution, artifact...)
- What does the generated images have in common?
  - high frequency
  - local feature
  - (keywords: gaussian residual, NPR...)

中文摘要：
- 資料退化：對訓練資料做多種增強以提升對退化樣本的穩健性，並調整增強參數以平衡 clean 與退化樣本表現。
- 跨生成器穩健性：各生成器有各自的特徵（特定 RGB 分布、artifact）；應找生成圖的共通點——高頻、局部特徵（關鍵字：高斯殘差、NPR）。

對本專案的解讀（2026-12-03，推測，未驗證）：
- 第 1 點對應 E2／E2c；「調參平衡 clean 與退化」提醒 E2c 後可能需調整退化增強的機率與強度（E2 即出現退化子集升、clean 降）。
- 第 2 點對應 E3（照助教提示版）；「RGB distribution」提示模型若依賴 SD／ADM 特有的色彩分布，對未見生成器會失效，因此只用殘差（NPR 或高斯殘差）作輸入，比與原圖並聯更貼近提示。
