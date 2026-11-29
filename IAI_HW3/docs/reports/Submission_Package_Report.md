# 學號 112511120 交件包（weighted_quarter）建置與乾淨環境驗證

日期：2026/11/29。狀態：交件 ZIP 已建置，乾淨解壓、新 venv 離線安裝與離線 GPU 推論均通過，1,000 筆預測與參考 CSV 逐位元組相同。使用者尚未確認 E3／Kaggle 收到此版本。

## 目的、範圍與預算

沿用 registry 的 `kaggle_candidate` = `weighted_quarter`（單模型、非 MLM、無集成；使用者回報 Kaggle 0.9122，未經獨立核驗），依 [演練流程](Package_Rehearsal_Report.md) 製作正式 `HW3_112511120.zip`。完成條件：ZIP 為白名單內容且逐檔 hash 通過；解壓後於不共用 site-packages 的新 Python 3.12 venv 離線安裝並推論；1,000 筆 ID／標籤及 CSV SHA-256 與 `outputs/weighted_quarter/predictions.csv` 相同。

這是封裝程序，不是新實驗。上限：0 次訓練、1 次完整 GPU 推論；不使用任何 MLM（本包不含 `src/mlm.py`）、不使用集成；不上傳任何平台。既有 checkpoint、CSV 與演練目錄未覆寫。依賴沿用演練留下的 wheelhouse（lock 與演練時 SHA 相同）離線安裝。

## 交付與結果

| 項目 | 結果 |
|---|---|
| 候選 | `weighted_quarter`（n^-0.25 類別加權 CE，單模型）；未重訓或更換 |
| ZIP | [HW3_112511120.zip](../../outputs/submission_112511120/build/HW3_112511120.zip)，407,990,621 bytes（約 408 MB），頂層資料夾 `HW3_112511120/` |
| ZIP SHA-256 | `d460756c34b4ad9ab4f17de19b77a7883e200dcaf9e705d7ded1559834fe1582` |
| 檔案數 | ZIP 內 29 個項目：28 個內容檔案＋`package_manifest.json`；ZIP 檔名白名單、逐檔 hash、解壓內容均通過（`verify_package.py` 28 檔） |
| manifest | `purpose` = `final submission`、`student_id` = `112511120`；SHA-256 `40b223462598c2013d7a3e821d4167b7f00362c3d15558660362523972c807d1` |
| 安裝 | 全新 Python 3.12 venv（`outputs/submission_112511120/venv`）從既有 wheelhouse 離線安裝 39 個 lock 版本套件，約 397 秒；`pip check` 通過 |
| 載入隔離 | 以 `-E -s` 執行並清除 PYTHONPATH；逐項核對 torch／transformers 等 distribution 位於新 venv，`src.*` 四個模組位於解壓包 |
| 推論環境 | Windows、RTX 3050 Laptop GPU、torch 2.9.1+cu126、CUDA 12.6、FP32、batch 2 |
| 推論結果 | 1,000 筆 `id,pred`、ID 與 benchmark 原順序相同、0 筆標籤差異 |
| CSV SHA-256 | `800684403958197f4de9e0641b829c3240e24e7f49f9de8253196bf5c7911294`，與 `outputs/weighted_quarter/predictions.csv` 逐位元組相同 |
| 離線證據 | `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`HF_HOME` 指向全新空目錄；推論後該目錄仍為空，載入包內預設 checkpoint |
| 成本 | 0 次訓練、1 次完整推論；推論程序約 58.1 秒（含 import／模型載入） |

機器可讀結果：[summary.json](../../outputs/submission_112511120/summary.json)。實際命令、工作目錄、退出碼與耗時：[commands.json](../../outputs/submission_112511120/verification/commands.json)；原始輸出在同一 `verification/` 目錄（[推論](../../outputs/submission_112511120/verification/predict.log)、[環境](../../outputs/submission_112511120/verification/environment.log)、[最後核對](../../outputs/submission_112511120/verification/verify_predictions.log)）。

## 封裝與重現

封裝使用 [package_candidate.py](../../tools/package_candidate.py) 的 `--student-id` 模式，README 來源為 [Submission_README.md](../Submission_README.md)：

```powershell
.venv/Scripts/python.exe -m tools.package_candidate --output-dir outputs/submission_112511120/build --student-id 112511120
```

白名單與演練相同，不含 `src/mlm.py`、MLM 或集成產物、開發 `.venv`、其他候選與基底權重。包內 `main.py` 仍保留 `pretrain-mlm` 子命令，但本包缺少 `src/mlm.py`，該命令不支援（README 已註明）。重訓指令為 weighted_quarter 原設定（含 `--eval-interval 0.5`、`--gradient-checkpointing`、`--eval-batch-size 2`），旗標均已用 `main.py train --help` 確認存在；本次未執行重訓。

## 限制與未完成

- 打包時 registry 的 `release_candidate` 尚為 `null`，因此 manifest 的 `release_candidate` 欄位為 `null`（`purpose`／`student_id` 已是正式值）；其後才在 registry 設為 `weighted_quarter`。manifest 未重建，以免改動已驗證的 ZIP。
- Kaggle 0.9122 為使用者回報，未經獨立核驗；本報告不改寫分數。
- 只測試 Windows＋NVIDIA GPU＋離線 wheelhouse 路徑；未測線上下載安裝、CPU 或其他作業系統。
- 未代為上傳 E3／Kaggle；E3 檔名核對、Kaggle 選定版本與回執仍須使用者確認。
- 驗證 venv 與解壓目錄位於 `outputs/submission_112511120/`（已被 Git 忽略），推論產生的 `outputs/predictions.csv` 留在解壓包內，不屬於 ZIP。

## 收尾檢核

| 項目 | 結果與證據 |
|---|---|
| 規範與範圍 | 通過：已讀 AGENTS.md；單模型、非 MLM、無集成、不訓練、不上傳；只改封裝工具、測試、文件、registry。 |
| 目的完成 | 通過：ZIP 建置、新目錄解壓、新 venv 安裝與離線推論完成，CSV 與參考相同。E3／Kaggle 收件確認尚未完成，不稱已交件。 |
| 查重與成本 | 通過：沿用演練流程與 wheelhouse；0 次訓練、1 次推論。 |
| 既有工作保全 | 通過：修改前 `git status` 乾淨；既有 checkpoint、CSV 與演練目錄未動，輸出於新目錄。 |
| 驗證證據 | 通過：`unittest discover` 166 個測試全過（含新增 `test_package_candidate.py` 3 個）；`pip check`、28 檔 hash、`inspect`、離線推論與 CSV 核對均退出碼 0。 |
| 實驗可追溯 | 通過：registry 登錄 `submission_112511120`，`refresh_experiments.py` 及 `--check` 通過（見回報）。 |
| 文件與狀態 | 通過：Work Plan、README 已同步；E3／Kaggle 使用者確認維持未勾。 |
| 交付誠實 | 通過：Kaggle 分數標示為使用者回報；限制與 manifest 的 `release_candidate` 為 `null` 已列出。 |

檢核：適用項 8／8 通過；不適用：無。此判定涵蓋交件包建置與乾淨環境驗證，不含平台收件確認。
