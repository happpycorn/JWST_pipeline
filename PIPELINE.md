# JWST 管線操作手冊

[環境與測試](README.md) · [5114／N159 成品與重建](Experience/Projects/n159/README.md) · [5114 結案經驗](Experience/Projects/n159/lessons.md) · [歷次校準實驗](NOTES.md)

## 校準與對齊

| 階段 | 入口 | 產出與確認方式 |
|---|---|---|
| 選資料 | `python -m telescopes.jwst scout` | 產生任務檔，用 `-o` 指定檔名。核對 proposal、儀器、波段和搜尋範圍。目標專屬的排除條件寫在 `targets/` 的 `SELECTION`。Scouting 統計依 MAST 紀錄分組 |
| Stage 1–3.5 | `python -m telescopes.jwst run`，加 `--attempts 3` 會重試失敗的波段 | 從 `01_raw` 到 `04_stage3/*final_i2d.fits`。Stage 3 用 Gaia/TweakReg 配準、背景匹配與 mosaic。Stage 3.5 從探測器切片的逐列殘差做 self-blur，再疊合 |
| 檢查背景 | [graph_bg_matcher.py](telescopes/jwst/graph_bg_matcher.py) 與 `python -m telescopes.jwst compare-background` | 檢查 offset、放大器足跡和接縫。遇到延展發射時，用分半曝光和保留區塊確認改動是否可重現 |
| 選做單波段解捲積 | `python -m telescopes.jwst deconv`、[stpsf_models.py](Toolkit/stpsf_models.py) `stamp` | 解捲積預設停用。個別波段用獨立輸出檢查 PSF 尺度、星點峰值及負環，通常在重投影前執行 |
| Stage 5 跨波段對齊 | `python -m telescopes.jwst align` 或 `run --align` | 指定波段，預設只做 WCS 重投影。每個波段應恰好有一個 Stage 3 成品。只有驗證過共同星點時才試 `--refine` |
| 分析與解混 | `python -m telescopes.jwst pca`、`python -m telescopes.jwst nmf`。成分已知時用 [unmix.py](Toolkit/unmix.py) | 明確記錄波段和 coverage。固定基底的 `*_excess` 是相對超額分量。跨天體需重新驗證光譜模板與尺度 |

`python -m telescopes.jwst run` 只會調度啟用的波段，`--filters` 可覆寫波段選擇。既有 Stage 3 成品預設整帶跳過。若確認需要接續原地後處理才用 `--resume-postprocess`。主管線的 `_run_manifests/` 記錄逐波段結果與設定，應查看每帶狀態。

預設的跨波段輸出為目標下的 `05_Aligned/`。比較新波段組合、WCS 或背景版本時，獨立入口用 `-o`，主管線搭配 `--align --alignment-output-dir`。指定路徑必須尚未存在。確認輸出中的 `alignment_manifest.json` 為 `complete`，並核對波段、輸入檔及模式。

新輸出的 `FOOTPRINT`（`MASKTYPE=OBSERVED`）記錄重投影後、補洞前的有限覆蓋。主影像可含補值。後續去星、估補與顯示應沿用這份覆蓋遮罩。較早的 `FOOTPRINT` 版本以補值後的有限像素定義，使用舊資料時需核對原觀測足跡。

## 5114 交接與重跑路徑

第 55 版用九個 NIRCam 波段。專案專用的 [tasks.json](Experience/Projects/n159/tasks.json) 記錄這九張 Stage 3 的波段範圍，用於重投影盤點。相同波段的全新時間範圍或觀測選樣需另外核對 exposure log 和各次輸入。F470N 在光路上搭配 F444W，任務和原始目錄寫作 `F444W;F470N`。

```bash
# 從儲存庫根目錄執行，輸出路徑可換成另一個尚未存在的位置
jwst_env/bin/python -m telescopes.jwst align "Proposal 5114" \
  --tasks Experience/Projects/n159/tasks.json -o "$HOME/n159-alignment-check"
```

`05_Aligned/` 是舊十波段共同畫布，含 F1000W，當時尚未產生對齊 manifest。第 51B 版直接把九張 Stage 3 投影到最終網格，接著做相對接縫修正、逐帶扣星和雲氣重建。上面的通用重投影指令用於檢查，成圖復刻從指南列出的 35、53D 兩份輸入開始。 [第 55 版重建指令](Experience/Projects/n159/README.md#重做第-55-版)

| 想處理的部分 | 5114 的入口或資料 |
|---|---|
| 未校準曝光與拼接 | 各濾鏡的 `01_raw/`、`04_stage3/`、TweakReg 切片、背景匹配記錄。發布備查在 `56_N159_Social/verification/` |
| F212N／F470N 訊號與接縫 | 13 相對校正的方法在 [seams.py](Toolkit/seams.py)。有號對比、分半曝光、背景交叉驗證與 F212N 試修的結論在 [背景實驗](Experience/Topics/background.md#relative-seam-correction-on-n159)，程式留在標籤 `before-unify` |
| 連續譜與超額分量 | [5114 固定六成分](targets/n159.py)、`06_NMF_fixed/` 的基底和報告，舊試驗與診斷放在分類索引 |
| 無星雲氣 | `51B_N159_Full/`、`53_N159_BandPSF/`、`53D_N159_AColorC/`。完整 recipe、依賴與保存方式見 [處理紀錄](Experience/Projects/n159/processing.md#重建分支與備份) |
| 星點比較與最終合成 | `47_N159_SimpleStars/`、`48_N159_V6/`、`54_N159_StarTrials/`。`python -m targets n159 picture` 將 53D 雲氣與 54F 全場星點合成 |
| 成圖、社群與封存 | 55 為 RGB16 母檔和全尺寸 JPG，56 為分享輸出、雙語內文和備查。`00_N159_Guide/功能索引.html` 按用途連到原始目錄，`00_N159_Guide/55/` 保存程式與 recipe 快照 |
