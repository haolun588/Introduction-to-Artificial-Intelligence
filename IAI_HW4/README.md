# IAI HW4：AI 生成圖片偵測

工作規範：[`AGENTS.md`](AGENTS.md)（開工前必讀）
作業規格：[`docs/HW4_Spec.md`](docs/HW4_Spec.md)
實驗總表：[`docs/Experiment_Results.md`](docs/Experiment_Results.md)

## 目前狀態
- 已完成：子專案骨架與規範；資料集已下載到 `dataset/`；`.venv` 與 `requirements.txt`；資料稽核（`scripts/data_audit.py` → `outputs/data_audit/`）；固定切分（`scripts/make_split.py` → `splits/split_seed42_val15.csv`）；E1 baseline 兩 seed（val 整體約 0.98，Kaggle 未知）。
- 進行中：E1 檢討完成，待決定是否上傳 Kaggle；前處理已定案，見 [`docs/Preprocessing_Plan.md`](docs/Preprocessing_Plan.md)。
- E2 已完成（退化增強，不採用，Kaggle 0.7780）；E2b 已完成（短邊縮放至 224，val 整體 0.9935，採用為新 baseline，Kaggle 0.7946）；E2c 已完成（E2b 前處理＋比照作業流程的退化增強，val 整體 0.9650，不採用，Kaggle 0.7135）；下一步 E3（照助教提示的 NPR 殘差輸入，以 E2b 為對照，待使用者指示才啟動）。
- 截止：2026/12/21（一）23:59（Kaggle 與 E3）。

## 參考資料
- NPR 殘差輸入概念：Tan et al., "Rethinking the Up-Sampling Operations in CNN-based Generative Network for Generalizable Deepfake Detection", CVPR 2024。依概念自行實作（`train.py` 的 `DetectorNet(input_mode="npr")`），未使用原作者程式碼或權重。

## 目錄
- `dataset/`：課程資料（不進 Git）
- `outputs/<run_id>/`：實驗產物（不進 Git）
- `saved_models/`：繳交用權重（不進 Git）
- `docs/`：規格摘要與實驗紀錄
- `scripts/`：資料稽核與切分腳本
- `splits/`：固定切分檔（進 Git）
