# N159 / Proposal 5114 管線筆記

> **這是歷史紀錄，指令保持當時的寫法。** `scripts/`、`tools/`、`n159/` 和 `core/skyloop.py` 已在 2026-12-26 併入共用模組，原檔在 git 標籤 `before-unify`。之後 `core/` 改為 `telescopes/jwst/`，`main.py` 改為 `python -m telescopes.jwst run`，`config.py` 裡 JWST 專用的值移到 `telescopes/jwst/settings.py`。儲存庫 `~/JWST` 改名為 `~/astro-pipeline`，C 槽資料夾 `Documents/JWST` 改名為 `Documents/Astronomy`。現在的指令看 [Toolkit](Toolkit/README.md)，每個功能搬到哪裡看 [functions.md](Toolkit/functions.md)，還沒解決的事看 [open-items.md](Experience/open-items.md)。

下方保留至 2026-09-18 的管線實驗與當時的待辦。第 55 版的定稿和第 56 社群輸出見
[N159 指南](Experience/Projects/n159/README.md)，可複用的做法見 [結案經驗](Experience/Projects/n159/lessons.md)，現行入口見
[PIPELINE.md](PIPELINE.md)。

## 2026-09-16：重新打開 5114，正式撤換四成分 blind NMF

使用者重新檢視後指出 NMF 結果與原先理解不同。逐像素對照證實舊四成分名稱不能
當物種辨識：在同一份 cropped-starless 資料上，舊 `H2_gas` 與固定模板的
`PAH_335_excess` 相關係數為 0.859、與 `H2_212_excess` 只有 0.484；舊
`line_470` 與 blue continuum 為 0.850、與真正 `line_470_excess` 只有 0.046；
舊 `PAH_dust` 則主要跟 mid/red continuum 相關（0.908/0.928）。根因是 N159 的
continuum 顏色有空間變化，單一 continuum 加三個 feature 的四槽模型自由度不足，
blind NMF 便拿掛著物種名稱的槽位補 continuum。

已把 `scripts/run_n159_constrained_nmf.py` 從一次性 trial 整理成正式可重跑模型：

- 三個 piecewise-linear continuum：F115W / F300M / F460M；
- 三個固定 feature column：F212N / F335M / F470N；
- 2.1218 與 4.6947 micron H2 候選線包含由 Pandeia throughput 算出的
  F210M/F460M leakage；
- 輸出一律叫 `*_excess`，明確表示不是校準物種 abundance；
- F212N 被 Siril clip 成零的像素只排除 H2 layer，不再丟掉其他五層；
- `scripts/run_nmf.py -t "Proposal 5114"` 的 auto model 現在會走這套六層固定模型；
  舊四成分只在明確 `--model blind` 時執行。

正式成品在 `Proposal 5114/06_NMF_fixed/`（六張 7389×7538 float32 FITS、basis、
report、preview），與先前 `08_ConstrainedNMF_cropped_trial1` 的六張像素值逐張完全
相同（最大絕對差 0、NaN mask 也完全相同）。這次修好的是「成分串名／模型自由度
不足」；`H2_212_excess` 與 `line_470_excess` 仍帶明顯矩形 mosaic background，
那是輸入 Stage 3 的 band-specific additive background，不能靠 NMF 錨定解決。
F335M excess 目前是三張 feature 中形態最可信的一張。

### 5114 全域投影規則（使用者 2026-09-16 補充，尚未執行全域投影）

現在的 7389×7538 cropped 圖是挑出的**高品質區域**。目前六層模型的 `W`
**光譜形狀是手工固定的**，裁切區只估計各波段尺度與 `sigma`，並未從資料學出
212/470 的成分；先前寫成「估計 W」不準確。最終範圍應是全域
14957×16170 圖。若沿用目前模型做全域投影，必須以
`--project-with 06_NMF_fixed` 沿用 cropped basis，不能在全域重新估權重，也不能
把 cropped 成品當作最終覆蓋範圍。全域 `starless_R_*.fits` 必須另外以同畫布
`R_*.fits` 判定真實觀測 coverage，因 StarNet 會在原本無資料處填值。已在程式
加入這些保護與獨立的 `06_NMF_fixed_full` 輸出預設；**尚未跑全域，且應先驗證
212/470 的可辨識性，不要把這條指令視為已核准的正式線圖製作步驟**。驗證後才執行：

```bash
jwst_env/bin/python scripts/run_nmf.py -t "Proposal 5114" \
  -p "starless_R_*.fits" --project-with 06_NMF_fixed \
  -o 06_NMF_fixed_full
```

全域投影會沿用 cropped 的固定模板與尺度，但 `H2_212_excess` 與
`line_470_excess` 的 Stage 3 背景問題不會因此消失；後兩者仍只能當診斷層。
若改進模型或上游背景，應從高品質裁切區重新驗證、儲存新基底，再投影全域。
每像素的相對誤差權重會根據該像素亮度計算，與固定的
`W/sigma` 不同，不應把這兩種「權重」混為一談。

### 212/470 未抽出預期訊號：重新診斷（2026-09-16）

使用者指出主要問題是沒有抽出訊號，不是矩形方塊太重。核對目前六層成品與原始
cropped-starless 波段（每 16 像素抽一點，214,399 個九波段共同正值像素）：
`line_470_excess` 中位數 1.85e-7，而 90 百分位 7.90e-6；原始
F470N/F460M 比值中位數 1.026、10/90 百分位 0.792/1.430。F470N-F460M
的 signed residual 在主星雲中甚至有大範圍負值。212 層雖有正值，背景與顏色
變化仍佔主導。對 500 個像素比對 200 輪投影與精確加權 NNLS，212/470 的
平均絕對差僅約精確解平均值的 0.008%/0.31%，所以不是迭代未收斂。
簡單換一個顯示拉伸或把殘差強制截成正值，不能視為抽出物理線訊號。需先確定
期望結構、驗證鄰近 continuum 的預測與背景處理，再決定資料驅動的解混模型。

使用者指出舊 `06_NMF` 已抽出明顯但不同的結構。直接讀舊 `nmf_basis.npz`：
`H2_gas` column 在 F335M 的載荷 1.022，高於 F212N 的 0.289；
`line_470` column 在 F212N 為 0.881，在 F470N 僅 0.036。
舊全域成分切到裁切區後，以每 16 像素抽樣，舊 `H2_gas` 與新版
`PAH_335_excess` 的 Pearson r=0.768，與新版 `H2_212_excess` r=0.387。
舊 `PAH_dust` 與新版 `continuum_mid`/`continuum_red` 的 r=0.734/0.711，
與新版 `PAH_335_excess` 只有 0.406。移除約 192 原始像素尺度的平滑結構後，
舊 `H2_gas` 和直接的 F212N-F210M 局部殘差相關只有 0.066，和
F335M-F360M 則為 0.395。這些是樣本內描述性相關，不是物種鑑定。
所以舊版兩張的絲狀／瀰漫結構不是憑空消失，而是舊 NMF 把它們放在了誤標的混合槽位；
不能因為它形態漂亮就稱為 2.12 或 4.70 μm H2。若要保留舊形態，應另標
「未辨識混合成分」，並與窄頻 excess 分開呈現。

### 212/470 有號殘差 A/B（2026-09-18；只跑裁切區）

依使用者同意，新增 `scripts/diagnose_n159_line_contrast.py`，在高品質裁切無星圖
上先作 8×8 面積平均（942×923 bins），用原始全域 `R_*.fits` 對應的裁切區
確認真實 coverage、每 bin 至少 75% 正值。對 212 與 470 各比較三種連續譜
顏色假設：平坦 Fν、近鄰兩波段斜率、較寬基線斜率；依 throughput 比例修正
F210M/F460M 的線重疊。保留正負殘差，不做正值截斷。結果在
`Proposal 5114/09_LineContrast_AB_crop/`，包含每模型 FITS、有號中位殘差、
模型 half-range、預覽與 `report.json`。half-range **只是模型選擇敏感度**，
不是統計誤差或線的偵測顯著度；Siril 圖沒有保留下 ERR/DQ。

結果：212 共同有效 811,975 bins，三模型同號 99.64%，有號中位殘差
6.85e-6；但 8×8 空間分區中位數 P10/P90 為 -1.18e-6 / 1.70e-5，
相對模型 half-range 中位數 3.11e-8 遠大。三模型一致並不能排除共同的
波段背景偏移；預覽仍有明顯矩形拼接結構。470 共同有效 869,465 bins，
三模型同號 91.27%，有號中位殘差 2.18e-7；主星雲大片是**負殘差**，
分區中位數 P10/P90 -7.59e-6 / 7.16e-6，模型 half-range 中位數
6.87e-7。不能將負殘差截零後把剩餘亮點視為穩健 4.7 μm 線圖。

這輪判定的是三種簡單連續譜模型之間的敏感度，尚未完成獨立曝光／模組的
split-half 驗證，也未分清分區差異中的儀器背景與真實瀰漫發射；**不升格為
正式 H₂ 圖，也不啟動全域投影**。下一個有價值的檢驗是回到個別
`*_tweakreg.fits`，在重疊區做獨立 split-half / 背景 A/B，並避免以高通
直接抹除可能真實的瀰漫訊號。

### 個別曝光 split-half / scalar-offset A/B（2026-09-18；單一 512² ROI）

新增 `scripts/diagnose_n159_split_half.py`，取 5114 observation `jw05114010002`、
F212N 最終 i2d 座標中心 (7500, 9500) 的 512×512 天區，把四次個別
`*_tweakreg.fits` 曝光投影至同 WCS。A 用曝光 1/3，B 用 2/4；F210M/F212N、
F460M/F470N 各自獨立處理，DQ `DO_NOT_USE` 排除，保留正負 SCI 值。
原始版本**不做**背景匹配，在 `10_LineContrast_split_half_roi/`；另做每波段
各曝光只對齊 scalar 零點的敏感度版本，在
`10_LineContrast_split_half_offset_roi/`。兩者都含 A/B 有號 FITS、
A−B、各波段 A/B coadd、預覽與 `report.json`，且絕不覆寫正式 mosaic。

原始 A/B：212 有號殘差中位數 A=-0.649、B=+0.489 MJy/sr，差約
-1.140；高斯 σ=4 原始像素後 A/B Pearson r=0.667，去除 σ=20 低頻後
r=0.481。造成整體偏移的主要是 F212N：其 A−B 中位 -1.012 MJy/sr，
F210M 只有 -0.015。F212N 個別曝光 1−2 約 -0.624、3−4 約 -1.397
MJy/sr；F210M 對應僅 +0.115、-0.146。這支持 F212N 個別曝光間
零點不一致，而不只是一張預覽圖的拉伸問題。

470 原始 A/B 殘差中位數 -0.596/-0.312 MJy/sr，σ=4 後 r=0.950，
去低頻後 r=0.756；主星雲的**負** F470N−F460M 結構在兩半都重現。
這是穩定的波段差異，不是正的 4.7 μm 發射線證據。F470N A−B 中位
-0.147 MJy/sr，F460M 約 +0.055。

在同一 ROI 用各波段四曝光共同覆蓋像素，估相對曝光 1 的純常數 offset
並扣除後，212 的 A−B 中位變成 +0.002、470 變成 -0.001 MJy/sr，
但 σ=4 A/B 相關只由 0.667→0.667、0.950→0.952；形態重現性幾乎
沒有因此改善。這是**零點敏感度實驗**，跨波段絕對零點已失去，不能以
扣後圖宣稱線強度或拿去當正式背景校正。兩半來自同 detector/visit，
仍可共享 flat/PSF/校正系統誤差；本 ROI 並不能代表整個星雲。

### 個別曝光背景面模型交叉驗證（2026-09-18；未採用）

使用者同意測試同波段曝光間的背景匹配。新增
`scripts/diagnose_n159_background_cv.py`，沿用上節 ROI 與原始
`*_tweakreg.fits`，每波段以曝光 1 為相對參考，把其他曝光與曝光 1 的
**同天空像素差**切成 32×32 tiles。棋盤格交錯 tiles 擬合 scalar 或
`a + bx + cy` 面，另一半 tiles 留出驗證；沒有把整片星雲當空白天空，
也沒有改正式 Stage 3。結果在 `11_Background_CV_roi/`，包含兩模型的
212/470 A/B FITS、plane 預覽與 `report.json`。

F212N 留出 tiles 的絕對誤差中位數（MJy/sr）：曝光 2 scalar→plane
0.188→0.182，曝光 3 為 0.165→0.130，曝光 4 為 0.203→0.201。
F210M 三曝光則 0.041→0.028、0.039→0.021、0.041→0.021。
**F470N 的 plane 沒有改善**（曝光 2/3/4：0.069→0.071、
0.095→0.095、0.086→0.088）；F460M 也基本沒有改善。
在 212 留出 tiles，上述修正使 σ=4 原始像素平滑後 A/B 相關
scalar 0.688→plane 0.734，但去除 σ=20 低頻後仍約 0.549，
A−B 像素 MAD 仍約 1.395 MJy/sr。470 的平滑相關反而
0.939→0.935；其重現的負結構依舊不是正的 H₂ 線。

這說明低頻零點／梯度是**部分**問題，尤其是 F212N，但 plane
對線圖細節沒有足夠改善。所有估計都是相對曝光 1 的**同波段**背景；
跨波段絕對零點仍未知，不能拿 plane 修正版當已校準線通量，更不能將
這個單 ROI 模型推到全域。**目前不採用 scalar 或 plane A/B 作正式成品。**

### F212N 相對背景校正的保守輸出（2026-09-18；單一 ROI，未採用正式圖）

依使用者要求實際產出 F212N 的相對曝光背景校正版；新增
`scripts/correct_n159_f212n_roi.py`，結果在 `12_F212N_relative_bg_roi/`。
只處理 observation `jw05114010002`、中心 (7500, 9500) 的 512² 天區；曝光 1
為任意參考零點。其他曝光各用棋盤格一半 32² tiles 擬合，另一半留出驗證。
只有留出誤差中位數比 scalar 改善至少 10%、且 P90 不增加超過 2% 才選 plane：
曝光 2/4 選 scalar，曝光 3 選 plane。輸出 F212N 校正後 A、B、平均圖及 A−B
FITS，不碰原始 tweakreg、Stage 3 或 NMF。

留出 tiles 的 F212N A−B 中位從 -1.007 改為 -0.012 MJy/sr，表示**相對零點**
對齊了；但 A−B MAD 從 1.202 增至 1.208，4px 平滑 A/B 相關從 0.9844
降至 0.9819，細部重現性**沒有改善**。報告明列
`adopt_for_stage3_or_h2_map: false`。曝光 1 自身背景、跨 F210M/F212N 的絕對零點
及整個視野的校正仍未知；這個局部 correction 不可外推或宣稱 H₂ 線圖。

### F470N 新版背景 matcher A/B：只有約 3–6% 改善，不採用

為了確認 212/470 的矩形塊是否能靠目前 hardened `graph_bg_matcher` 解掉，先只對
較小的 F470N 重算 192 張 tweakreg 切片，輸出獨立
`Proposal 5114_F470N_bgv3_test_i2d.fits`，沒有覆寫正式成品。新版從 4,937 組
幾何相交候選選 2,210 組，得到 996 條實際有效約束；edge residual RMS=0.0865、
P95=0.170、max=0.495，offset 範圍 -0.619 到 +0.499（舊版為 -1.01 到 +0.24）。

把測試 coadd 投到既有 cropped WCS，只替換 F470N、其他八個波段與 StarNet 結果
完全不動後重算六層模型：新舊 `line_470_excess` Pearson r=0.996。signed excess
的低頻 block-median P90-P10 只從 1.097e-5 降到 1.063e-5（約 3%）；F470N 本身
約改善 5%，矩形邊界仍明顯。結論是問題不只是舊 cache/median，而是「每切片只解
一個 scalar offset」的模型不足，或切片內仍有梯度；**不採用此測試成品，也不把
同一條路浪費到 768 張的 F212N**。真正後續需做 sky-model/self-calibration 或
per-slice plane，同時用 A/B 證明沒有吃掉真實大尺度發射；不能拿成品高通冒充修復。

## 2026-09-15：N159 封存，先修管線安全性

使用者確認 N159 可視為完成，不再追補 C 槽缺少的舊波段。現有 NMF、SpectralMix
與 constrained-NMF 成品視為研究快照；後續修正以「下一個目標不能誤跑或產出
無法追溯的混合資料集」為優先，不回頭覆寫 N159。

已完成第一輪 hardening：

- `main.py` 遇到既有 Stage 3 成品預設整段跳過，不重複套 self-blur；跨波段對齊
  改成 `--align` 明確要求才執行。
- 每次主管線執行把所選 tasks、完整 config 與逐波段狀態存進目標的
  `_run_manifests/`。
- 對齊只接受任務清單或命令列明確指定的波段；輸出目錄若混有範圍外舊檔，預設
  中止。每輪另寫 `alignment_manifest.json`。
- astroalign 二次精修預設停用。明確啟用時會檢查畫布實際位移、旋轉、尺度和
  matched-source RMS，不再只印容易誤導的 similarity-transform translation。
- 新 aligned 成品在無覆蓋區保留 NaN，並附壓縮 `FOOTPRINT` extension。
- self-blur 在 tweakreg FITS 寫完成標記；完整群組不會重做，部分完成的群組則
  停止並要求人工處理。
- 背景圖若因有效 overlap 失敗而不連通，現在拒絕求任意 offsets。v3 cache 會保存
  每張 tile 的 offset/degree 與最差邊殘差，並以輸入檔 size+mtime 辨識內容版本；
  同名 tweakreg 被 self-blur 或重跑覆寫後不再誤用舊 offsets。舊 cache 不再採信。
- 新增合成 FITS 單元／整合測試。正式資料沒有被這輪修改。

尚未解決的主戰場仍是 `graph_bg_matcher` 對填滿視野的延展發射會誤解 tile DC
offset。這次先加可診斷性與失敗保護，沒有在缺乏真實 A/B 成品驗證時擅自替換
科學演算法。

---

## 已完成的波段（15 個，全部）

| 群組 | 像素尺度 | 波段 | 成品大小 |
|---|---|---|---|
| MIRI | 0.110″/px | F770W, F1000W, F1280W, F1500W, F2100W | 各 23 MB |
| NIRCam LW | 0.063″/px | F300M, F335M, F360M, F460M, F444W;F470N | 各 218–219 MB |
| NIRCam SW | 0.031″/px | F115W, F140M, F187N, F210M, F212N | 各 922 MB |

成品位置：`Proposal 5114/<波段>/04_stage3/Proposal 5114_<波段>_final_i2d.fits`

**注意波段數是 15 而不是 16** —— `F444W;F470N` 是雙濾鏡的同一次觀測，只產生一個成品。第一版 `run_alignment_job.py` 把預期數量寫死成 16，結果把對齊擋掉了；現在改成依「有 `04_stage3` 目錄的波段都該有成品」動態判定。

四個 NIRCam 短波波段的耗時：F140M 294.5 分、F187N 394.4 分、F210M 339.4 分、F212N 358.9 分，合計 23.12 小時（成功 4 / 失敗 0）。

---

## 待辦 #3：F187N 背景不平（新，優先）

使用者檢視 `Proposal 5114_F187N_final_i2d.fits` 後回報背景疑似不平。這是看圖得到的觀測結果，不是猜測。

### 先量化，不要先猜

1. 把成品切成網格量中位數，畫出背景面，判斷不平屬於哪一種：
   - **大尺度梯度** → 指向資料本身或天體訊號
   - **逐塊階梯狀（沿 tile / detector 邊界）** → 指向背景匹配解錯
   - **隨機** → 指向別的地方

   這一步決定後面往哪個方向查。圖內文字一律用英文（本機 matplotlib 沒有 CJK 字型）。

2. 拿 **F140M 當對照組**：同樣 768 張、同畫布尺寸（14955 × 16168）、同流程。若 F140M 平而 F187N 不平，問題就在這批資料，而不在 `core/graph_bg_matcher.py` 的演算法。

3. 檢查解出來的 offsets 分布（`04_stage3/_bg_offsets_cache_*.json`），看有無離群值或系統性漂移。

### 兩個嫌疑點（尚未驗證）

- **窄帶發射線污染**：F187N 是 Paschen-α（1.87 μm），視野裡佈滿真實的延展星雲發射。背景匹配靠影像重疊區的差值求解，發射線會被當成「背景」吃進去，可能把天上真實的梯度誤判成儀器 offset。
- **沒有梯度項**：目前每張影像只解一個純量 offset。單張影像內部若本來就有斜面，會原封不動留在成品裡。

### 排除項

這個波段是在使用者同時玩遊戲時跑的，主機資源被瓜分 —— 但那隻影響速度，不影響數值，**不是**這個問題的原因。

---

## Stage 6：PCA 降維 — 已完成，2026-08-18

`core/pca.py` + `run_pca.py`。輸出寫進 `Proposal 5114/06_PCA*/`，暫存在 `/tmp/jwst_pca_tmp`。

### 演算法要點

分兩趟逐橫帶掃過畫布，因為 10 個波段 × 120.6 Mpix × float64 = 9.6 GB 裝不進 11 GB 記憶體。第一趟累加交叉乘積矩陣求出相關係數矩陣，第二趟才投影。分塊累加與「整塊一次算完」比對過，一致到 1e-13。

用**相關係數矩陣**而不是共變異數矩陣：波段之間的通量尺度差好幾個數量級，不先標準化的話 PC1 會被最亮的波段主導、變成它的複製品。

### 有效像素的判定

`_valid_mask` 把 NaN 與 0.0 都視為無資料。0.0 的部分見上面 Stage 5 的說明。**這個判斷不能套用在 StarNet 的輸出上** —— 見下面的坑。

### 目前採用的流程

1. 用**去星**影像算 PCA 基底，特徵向量因此描述星雲的光譜行為，不被星點扭曲
2. 把**原圖**投影到同一組基底（`--project-with`），星點自然留在成品裡
3. 使用者之後直接對 6 張主成分拔星，不必對 10 張原圖各拔一次

`--project-with` 會讀輸出目錄裡的 `pca_basis.npz`（存 mean / std / 特徵值 / 特徵向量 / 波段名）。FITS header 裡的 `PCAL##` 只有載荷、缺 mean 與 std，重建不出同一組投影，所以基底必須另存。

### 可加圖層的投影（`--additive`）

原圖 = 星雲層 + 星點層，而 PCA 是線性的：

```
score(原圖) = Wᵀ·(x_原 − mean)/std = Wᵀ·(x_星雲 − mean)/std + Wᵀ·(x_星點/std)
```

平均值已經在星雲那一項扣掉了，所以投影星點層時**只除以 std、不減 mean**（`--additive`）。實測兩層相加對回原圖，中位絕對差 1e-7，正是 float32 精度。

**不要對星點層單獨做 PCA**：星點層幾乎全是零，協方差會被「有沒有星」主導；每顆星有自己的 SED，不存在少數共用成分；最要緊的是那會得到另一組基底，星點與星雲的顏色座標互不相通、合不回去。

### 正規化

`--normalize minmax --target 0.2,0.8` 用實際最小最大值當錨點，不砍任何離群值，兩端各留 20% 給後續拉伸。`percentile` 模式改用分位數當錨點、主體攤得開，但超出範圍會被截斷。轉換參數寫在 header：

```
raw = (norm − PCANT0) / (PCANT1 − PCANT0) × (PCANHI − PCANLO) + PCANLO
```

⚠️ 每個成分是**各自**用自己的 min/max 縮放，六張的倍率不同（實測 PC2 跨度 5874、PC5 是 26577）。若下游要把成分相加成色彩通道，這等於隱含改掉了成分之間的相對權重。需要保留原本強度的話得讓六張共用同一組 lo/hi。

### ⚠️ 坑：StarNet 的輸出不能拿來當遮罩，而且不保證可加

StarNet 的工作範圍是 `[0, 1]`，它會把負值截在 0，又會把原本無資料的區域填滿看似合理的數值。所以：

- 去星檔裡的 `0` 可能只是被截掉的背景雜訊，不是缺資料
- 真正缺資料的地方反而被填了捏造的值

因此跑去星版時**遮罩一定要從未經處理的原始檔取**（`--mask-from "cropped_R_0*.fits"`），否則會同時誤刪正常背景、又把捏造的像素當觀測值。

更嚴重的是**分解不保證可加**。2026-08-18 這批（10 波段、120.6 Mpix）逐波段檢查 `|starless + starmask − 原圖|`：

| 波段 | starless 最大值 | starmask 最大值 | 分解失敗像素 |
|---|---|---|---|
| **F187N** | **1.0002** | **5526.9** | **21,847** |
| F444W;F470N | 0.0493 | 0.1717 | 3,955 |
| F212N | 0.0083 | 0.6166 | 2,881 |
| 其餘 7 個 | < 0.11 | < 0.08 | 288–1,768 |

F187N 有一個像素的 starless 輸出是 **1.0002，撞到 StarNet 的上限**，對應的 starmask 變成 5527（原圖只有 0.054），在 PC5 造成 −1.6e7 的分數、比正常值大四個數量級。全部 26,132 個像素（0.022%）分解失敗，集中在 F187N。

原因是 F187N 是窄帶，Paschen-α 的亮結比連續譜亮得多，動態範圍遠大於其他波段，送進 StarNet 前沒壓縮就會溢出。要拿乾淨的星點層，得把 F187N 先壓縮再重跑那一個波段的去星，其他九個不必動。

**教訓**：驗證可加性時不能只抽一個波段。第一次只驗了 F115W（誤差 5e-11）就下結論說「嚴格可加」，逐波段查完才發現 F187N 整個壞掉。

### Siril 檔名還原

Siril 匯入序列會把檔案改名成 `R_00001.fits`…，對應表寫在 `*_conversion.txt`。`_resolve_band_names` 會讀它把波段名稱還原，否則報告與載荷圖上只會是無意義的流水號，看不出哪個主成分由哪個波長主導。

## Stage 7：解捲積 — 功能完成、預設關閉，2026-09-16

`core/deconv.py` + `make_psf.py` + `run_deconv.py`。由於 Richardson-Lucy 的結果對 PSF 與迭代數很敏感，主管線的 `config.DECONV_ENABLED` 預設為 `False`。需要時可用 `scripts/run_deconv.py` 對個別 Stage 3 成品手動執行，輸出到 `<波段>/05_deconv/`。

### 為什麼需要兩個虛擬環境

`stpsf` (原 WebbPSF) 要求 `numpy<2.4.0`，而 `jwst_env` 用的是 2.4.4。裝在一起會把 numpy 降級，連帶影響 Stage 1&2 的 worker 子行程。所以 stpsf 另外裝在 `stpsf_env`，`core/deconv.py` 的 `make_theoretical_psf` 以子行程呼叫 `make_psf.py`，兩邊靠 FITS 檔當介面。

兩者都不進版控。放置位置刻意分開：**`stpsf_env/` 留在專案目錄旁**（跟 `jwst_env` 一致，那是環境不是資料），**129 MB 的參考資料放在 `ROOT_DIR/stpsf_data/`**，跟 `CRDS_cache` 同一層 —— 兩者性質相同，都是外部下載的參考檔，集中在資料碟才好備份與搬移。

重建方式：

```bash
python3 -m venv stpsf_env
stpsf_env/bin/pip install stpsf

mkdir -p "$ROOT_DIR/stpsf_data" && cd "$ROOT_DIR/stpsf_data"
curl -L -o d.tar.gz "https://stsci.box.com/shared/static/kqfolg2bfzqc4mjkgmujo06d3iaymahv.gz"
tar xzf d.tar.gz && rm d.tar.gz
```

資料檔的下載網址寫在 `stpsf/utils.py` 裡，之後版本可能會變，屆時從那裡找。

### 兩個 STPSF 的坑

- **NIRCam 長波偵測器叫 `NRCA5` / `NRCB5`，不是 `NRCALONG`。** 用字串比對 "LONG" 篩選會全部漏掉，把短波濾鏡送進長波偵測器會直接丟 `RuntimeError: The requested wavelengths are too short for NIRCam long wave channel`。現在改成設好濾鏡後問 `inst.channel`，讓 stpsf 自己判定 short/long。
- **MIRI 的 `MIRIFULONG` / `MIRIFUSHORT` 是 IFU 的偵測器**，成像只有 `MIRIM`。

### 像素尺度必須對齊

理論 PSF 算出來是在偵測器尺度 (NIRCam 短波 0.031327″/px)，但疊合成品是重投影到自訂畫布上的 (實測 N159 是 0.030697″/px)。解捲積的核心必須跟資料同尺度，所以 `make_psf.py --match <成品>` 會從成品的 WCS 讀出尺度並重取樣。預設對該波長的全部 8 顆偵測器各算一次再平均，因為成品本來就是多偵測器疊起來的。

### 有效 PSF 確實比理論 PSF 寬，但影響沒有想像中大

原本的顧慮是「經過 dither、羽化與 sigma-clip 疊合，成品的有效 PSF 比單張曝光寬，用理論 PSF 會過度銳化」。實測 N159 F115W：

| PSF 來源 | FWHM |
|---|---|
| 理論 (STPSF) | 1.95 px |
| 經驗 (從成品星點量) | 2.52 px |

有效 PSF 確實寬了 **29%**，顧慮成立。但兩者解出來的結果都收斂到 FWHM 1.954 px，理論 PSF 只是銳化得比較保守 (逐星中位比 0.756 vs 0.707)、峰值提升較少 (2.37x vs 2.81x)，振鈴兩者都極輕微。**預期中的「理論 PSF 會明顯過度銳化」並沒有發生。**

兩條路都保留：`run_deconv.py --psf <檔案>` 用外部 PSF，不給則從影像自己的星點量經驗 PSF。

### Richardson-Lucy 的三個前提

1. **要求非負**。天文成品扣完背景後背景區有大量負值，直接餵會發散。解之前整體加偏移讓最小值為正，解完扣回 —— 線性平移不影響卷積關係。
2. **不吃 NaN**。先記下遮罩、填成背景值，解完把 NaN 寫回去。
3. **迭代次數沒有正確答案**。越多越銳利，也越放大雜訊。預設 15。

實測流量守恆到 **−0.0000%**，這是 RL 的正確行為：它重新分配光而不創造光。

### ⚠️ 經驗 PSF 的平台問題

第一版的經驗 PSF 做出來，解捲積後圖上散布著暗方塊，尺寸 **34×33，正好等於 PSF 的 33×33**。原因是星點切片裡的局部背景沒扣乾淨 (原本只扣全域中位數，但星團與星雲的背景隨位置變化)，在疊出來的 PSF 上留成一層平台；RL 把平台當成星光，於是在每顆星周圍挖掉一個 PSF 大小的方形凹陷。

修正是兩層：改用 `Background2D` 扣二維背景模型再取切片，然後把 PSF 外圈中位數當平台估計扣掉。外翼/峰值從 **1.90e-3 降到 3.16e-4**。程式會自己檢查，`wing_ratio > 1e-3` 就印警告。

**這個數字是判斷 PSF 乾不乾淨最有用的單一指標**，換資料時先看它。

---

## 跨波段對齊（Stage 5）— 已完成，2026-08-17

耗時 234.2 分，15 個波段全部寫入 `05_Aligned/aligned_<波段>.fits`（各 1.94 GB，共 29 GB）。全局畫布 **14959 × 16171（242 Mpix）**，幾乎等於 NIRCam SW 單一波段的尺寸 —— 代表 MIRI 視野落在 NIRCam 短波足跡之內，那 0.72′ 的中心偏移沒有撐大畫布。

### 結果一：astroalign 精對齊對 15 個波段全部失敗，等於沒有作用

基準是 **F1000W**（MIRI 10 μm，由 `rglob` 順序決定）。其餘 14 個波段在標準門檻 σ=5.0 與寬容門檻 σ=2.5 都「星點數量足夠但無法收斂匹配」，全部退回「直接沿用原始 WCS 投影結果」。

所以**成品是純粹的 WCS 重投影，沒有套用任何像素層位移**。

以結論而言這是對的 —— 每個波段在 Stage 3 都已用 TweakReg 絕對對齊到 GAIADR3，本來就不該再有位移可修。但要注意：我們是**靠失敗**得到這個結果，不是靠「量到位移接近零」，所以無法區分「這步多餘」與「這步壞掉」。

失敗原因很明確：日誌顯示每次都是「200 個參考星點 / 200 個目標星點」，偵測被截在最亮的 200 個。MIRI 10 μm 最亮的 200 個是塵埃結節，NIRCam 最亮的 200 個是恆星，兩組沒有共同的點源可組三角形，`astroalign` 當然收斂不了。換一個 NIRCam 短波當基準或許能收斂，但那只會證明它算出接近零的位移 —— 對成品沒有幫助。

**建議**：把第二階視為可移除。若要保留，先改成「NIRCam 短波當基準」並把結果與純 WCS 投影相減，確認差異接近零再說。

### 結果二：⚠️ 成品裡沒有任何 NaN，缺資料一律變成 0.0

`_fix_nans_and_edges`（`core/alignment.py:40`）做兩件會改變數值的事：

1. **足跡內部的 NaN 破洞**用高斯核內插填補（`interpolate_replace_nans`）。各波段填補量從 19.3 萬（F212N）到 **437 萬（F2100W，約佔畫布 1.8%）**。
2. **足跡外的所有像素設為 0.0**，最後再 `np.nan_to_num(..., nan=0.0)`。

後果是成品中「沒有觀測到」與「觀測到通量為零」變得無法區分。MIRI 的視野比畫布小，所以 MIRI 那幾張的邊緣有大片 0.0 並不是真的量到零。

**這對待辦 #2（PCA）是硬傷**：PCA 會把那些 0.0 當成真實測量值，在無覆蓋區產生假的跨波段相關性。做 PCA 之前必須先解決 —— 或者取所有波段的覆蓋交集，或者另外保留一份有效像素遮罩（footprint），不要直接吃 `05_Aligned` 的成品。

### 重跑方式

```bash
jwst_env/bin/python scripts/run_alignment_job.py
```

會先確認每個有 `04_stage3` 目錄的波段都有成品，不足就停住不跑（缺波段跑出來的結果之後還是得整批重跑）。輸出寫進 `Proposal 5114/05_Aligned/`，**不會覆蓋 `04_stage3/*_final_i2d.fits`**。

## 尚未決定的事

- **MIRI 與 NIRCam 之間 0.72 角分的儀器焦平面偏移**要怎麼處理 —— 那是真實的物理偏移，不是對齊誤差。對齊會把兩者投到同一張聯集畫布上，邊緣因此會有大片只有單一儀器覆蓋的區域。

  **對齊程式本身不需要重寫。** `core/alignment.py` 的 `run_alignment` 做三件事：(1) 對所有波段成品算共同 WCS、(2) 重投影、(3) 用 astroalign 特徵匹配做像素層位移微調。第 1、2 步正是待辦 #2（PCA）需要的，可直接沿用。

  有疑慮的是第 3 步，而且疑慮不在實作品質，在於它可能根本多餘：每個波段在 Stage 3 都已經用 TweakReg 絕對對齊到 GAIADR3，16 個波段本來就在同一個絕對座標系裡。在上面再疊一次特徵匹配的位移，有可能是**引入**誤差而非消除誤差 —— 尤其 MIRI 源少，而且 1.15 μm 的星點與 21 μm 的塵埃形態完全不同，特徵匹配未必配得對。

  因此執行時的作法：先量出第 3 步算到的位移量。接近零 → 確認整步可跳過；不接近零 → 先查清楚它抓到的是 TweakReg 殘差還是自己配錯，不要直接採信。
- **日誌清理**：建議保留 `n159_run_20260813_033110.timestamped.log`、`..._v9.log`、`..._v12.log`、`n159_lw_v3_20260816_040420.log`，其餘約 10 個可刪。使用者尚未拍板。
- **中繼檔清理**：每個波段的 `02_stage1`（55 GB）+ `03_stage2`（43 GB）在 Stage 3 完成後即可刪除，`run_stages_1_and_2` 會先檢查 `03_stage2` 的 cal 檔（`core/pipeline12.py:153`）。目前空間充足，**沒有清理的必要**。
  - ⚠️ **F1000W 不要動。**

---

## ⚠️ 待辦：Terzan 5 跑完後把 ROOT_DIR 改回 C 槽

目前 `config.ROOT_DIR` 指向 `/mnt/d/Processed_JWST_Data`，那是為了塞下 Terzan 5
（189 GiB 原始檔，推估膨脹到約 1.1 TB，而當時 C 槽只剩 829 GiB）。使用者要求
**之後的目標寫回 C 槽**，這次就跑完不動它。

現在不改是因為正在跑的管線已經把 config 載進記憶體，而且 `run_deconv.py`、
`run_pca.py` 這些輔助腳本都是靠 `ROOT_DIR` 找資料 —— 中途改掉會讓它們找不到
Terzan 5 的檔案。等這一輪結束再改：

```python
ROOT_DIR = Path("/mnt/c/Users/happp/Documents/JWST")
```

`REFERENCE_DIR` 不必動，它本來就指著 C 槽的 CRDS 快取與 STPSF 資料。

要在 C 槽放得下後續目標，得把清理真的打開（`CLEANUP_DRY_RUN = False`），那能
回收約 60%；或者從任務清單裡拿掉某個濾鏡。

## Stage 1&2 destriping 的隱蔽 bug — 已修好，2026-08-25

### 症狀

Terzan 5 F115W 疊合成品的星團核心附近有一塊明顯比周圍亮 4 倍、雜訊高 6 倍
的斑塊，邊界銳利，不是星團本身平滑的表面亮度分佈。

### 追查過程

1. 用 Stage 3 的背景 offset 快取（`_bg_offsets_cache_*.json`）反查，發現斑塊
   覆蓋範圍剛好對應 `jw05502004001` 這個 visit 的 `nrcb1`/`nrcb3`——這兩個
   偵測器在全場 768 張切片裡拿到最大的修正 offset（-3~-8，其他張大多
   ±1~2），而且是全部 8 個 dither 一致性地異常（同一 visit 的另外 6 個
   偵測器 nrca1-4/nrcb2/nrcb4 offset 都正常）。
2. 比對原始（尚未 destripe）的 rate.fits：004 跟同天區的 001 幾乎一樣
   （median 6.876 vs 6.788，p20 2.460 vs 2.224，star_mask 遮罩比例 16.67%
   vs 17.87%）——**排除「這個 visit 原始背景本來就比較低」的可能**。
3. 直接重放 `_destripe_single_amp_1f` 的 `Background2D` 呼叫並檢查
   `npixels_mesh`：004 在 `exclude_percentile=10` 這一級「成功」了（沒拋
   例外），但 64 個方格裡只有 **2 個**真正合格（`npixels_mesh` 超過門檻），
   其餘 62 格全靠這 2 格內插——結果是一張幾乎完全平坦的假背景（1.613~
   1.616），而同天區 001 用 `ep=30` 算出的才是真正該有的樣子（1.27~
   10.65，波動了快一個量級）。這張假背景後續拿去算逐行 1/f offset，背景
   估太低會讓每一列都被過度扣減，整張圖最終背景貼近 0。

### 根因

`core/pipeline12.py` 原本的 exclude_percentile 階梯（見
`config.DESTRIPE_EXCLUDE_PERCENTILES`）只在 `Background2D` **拋例外**時才
往下一級放寬。但擁擠視野下，`ep=10` 可能只讓 2、3 個方格通過「遮罩比例
夠低」的門檻，`Background2D` 不會報錯，而是直接拿那 2、3 格內插出一張
不具代表性的假背景——這是比「直接失敗」更危險的靜默錯誤模式。

**這不是單一 visit 的孤立事件**：把全部 297 個 `DSTRPEP=10` 的 F115W 切片
重新跑一次 `Background2D` 檢查，有 **81 個（27.3%）**落在同樣的失效模式；
扣掉裁切區跟已排除的 004 nrcb1/nrcb3 後，目前保留的 320 張 tile 裡還有
**26 張**帶著這個問題（背景被過度估低，Stage 3 的圖論修正雖然會給一個
補償 offset，但沒辦法完全還原正確的空間變化）。

### 修法

`_destripe_single_amp_1f` 裡 `Background2D` 成功後，額外檢查「真正合格
（未被排除）方格的比例」（`bkg.npixels_mesh >= box總像素*(1-ep/100)`），
低於 `config.MIN_VALID_BOX_FRAC`（設 0.3，異常案例實測 0.016~0.031、正常
案例 0.797~0.922，margin 很大）就視同這一級失敗，繼續往下一級升級，不能
只看有沒有拋例外。

驗證：004 nrcb1 amp0 套用修法後從 `ep=10`（valid_frac=0.031，拒絕）正確
升級到 `ep=30`（valid_frac=0.797，採用），算出的背景 median=5.369、range
[1.539,10.664]，跟同天區 001 的合法結果（median=5.137、range
[1.270,10.653]）幾乎一致——證實這條路本來就該走到 ep=30，只是舊邏輯提早
被那 2 個僥倖及格的方格騙走了。

已部署到 `core/pipeline12.py`（連同 `config.MIN_VALID_BOX_FRAC = 0.3`），
F200W/F277W/F356W 之後跑 Stage 1&2 會自動套用。**但這個修法只影響「還沒
處理過」的檔案**——`_process_single_exposure` 一看到 cal 檔已存在就直接
跳過，F115W 已完成的 768 張不會自動重新 destripe。想清掉那 26 張殘留問題
得手動刪掉對應的 `_ampN_rate.fits` + `_ampN_cal.fits`（parent 未切分的
`_rate.fits` 還在，不用重跑 Stage 1）強迫重算——這次先沒動，跟主管線搶
資源風險 > 收益，留著當後續清理項目。

### 順手做的另一件事：空間裁切

使用者確認 mosaic 沿 Dec 方向有三塊互不相連的 dither 群，只有中間那塊蓋到
星團核心，上下兩塊之後會 crop 掉不用。加了 `config.CROP_DEC_RANGE`，在
`downloader.py`（下載完成後）跟 `mosaic.py`（Stage 3 吃 cal/tweakreg 檔案
前）兩處過濾掉裁切區外的曝光——F115W/F277W 省 50%、F200W/F356W 省
28.6%，不用等疊合完才裁切。

## 逐行 1/f 修正：官方 refpix 已經做過，我們是疊上去的 — 已改為選擇性，2026-08-25

### 起點

使用者在 Siril 裡看出成品背景不平，且指出「整條都比較低」。追下去發現亮源
旁邊有低於天空的凹陷 —— **真實天光只會從亮源往外單調衰減到天空值，不可能
掉到天空值以下再彈回來**，所以那必然是演算法扣過頭。這個判準可以寫成程式，
不必靠肉眼：找「連通的、低於天空的區塊」，純雜訊的負向像素是零散的，不會
成片。同一檔案 destripe 前 0 個大凹陷、之後 3~4 個。

### 病灶定位

兩步各自換遮罩交叉比對，確認是**逐行中位數**那一步，不是 Background2D
(把 Background2D 的遮罩加重反而讓某檔案從 4 個凹陷惡化到 27 個)。
`offset = median(該列未遮罩像素)` —— 亮星暗翼每個像素只比天空高 1~2σ，
3σ 逐像素門檻**按定義就遮不住**，它們混進該列中位數把 offset 拉高，整列
一起被扣過頭。這解釋了為什麼瑕疵是橫帶狀。

### ⚠️ 關鍵發現：官方 refpix 早就做過 1/f 修正了

`Detector1Pipeline` 的 `refpix` 步驟預設就開著，rate 檔頭
`S_REFPIX = COMPLETE`。它用偵測器邊緣**不感光的參考像素**量測讀出偏移，
**結構上不可能被星光汙染**。我們這套逐行修正是疊在它之上的額外步驟，也是
過扣的唯一來源。使用者問「官方出的圖都沒這問題啊?」正是這個原因。

補上「官方原樣、完全不做我們這步」的對照組後 (43 個切片)：

| 路徑 | 有過扣 | 面積%中位 | 面積%平均 |
|---|---|---|---|
| 官方原樣 | 17/43 | 0.000 | 0.080 |
| 現行 (median 無條件套用) | 35/43 | 0.242 | 0.292 |

**什麼都不做比我們的處理乾淨 3.7 倍**，32/43 個切片因為多做這一步而變糟。

其他試過但不採用的路線：`clean_flicker_noise` (jwst 內建、預設 skip) 單獨
使用平均值毫無改善 (0.283 vs 0.287)；跟我們的 destriping 疊加更是災難
(0.902，35/44 惡化，等於重複扣減)。遮罩膨脹只能到 0.144。mode 估計量把
過扣壓到最低 (0.032) 卻讓 36/43 切片條紋惡化 —— 每列只有約 435 個可用
像素，直方圖峰值變異太大，而「逐列 offset 抖」本身就是條紋；加平滑救條紋
會連過扣的好處一起抹掉。

### 但這步不是全無價值

條紋的分佈顯示成本與收益**分在不同切片上**：

| 切片類型 | 數量 | 對過扣 | 對條紋 |
|---|---|---|---|
| 低條紋 (refpix 已夠好) | 29 | 0.071→0.125 惡化 76% | 0.0529→0.0501 只好 5% |
| 高條紋 (真的有殘留) | 14 | 0.097→0.108 惡化 11% | 0.2331→0.1686 改善 28% |

### 採用的做法

`_destripe_single_amp_1f` 開頭先量殘留條紋，低於 `DESTRIPE_STRIPE_THRESHOLD`
就整段跳過；超過才做，且估計量從 median 換成 `DESTRIPE_ROW_PERCENTILE`
(20 百分位 —— 星光汙染是單邊的，中位數剛好坐在汙染生效處，低百分位坐在
之前；它造成的低估對每列一致，只是墊低一個常數，Stage 3 背景配對會吸收)。

用實際部署的程式碼跑 48 個切片驗證 (套用 18、跳過 30)：

| | 過扣面積平均 | 條紋平均 | 條紋90% | 條紋最大 |
|---|---|---|---|---|
| 處理前 | 0.080 | 0.1116 | 0.2882 | 0.3482 |
| 處理後 | 0.078 | 0.0907 | 0.1840 | 0.2290 |

過扣完全沒增加 (有過扣的切片 17→17，一個新的都沒製造)，條紋好處全拿。

### 保留

- 門檻與百分位是在 **F115W / 模組 B / Terzan 5 擁擠核心**上校準的，其他
  波段目標可能要重新校準。
- 管線裡用的是只靠 star_mask 的便宜條紋指標；校準門檻時用的是需要判定
  遠場的版本 (在擁擠場會失效)。兩者相關係數 0.9917，代理門檻 0.070 對應
  遠場版 0.10，44 個切片只有 1 個判定不同且剛好卡在門檻上。
- **F115W 裁切區內只有模組 B**：192 個曝光裡 nrca1-4 各 24 個全部落在被
  裁掉的上下兩塊，保留的 80 個全是 nrcb1-4。這是 dither 設計加裁切範圍的
  必然結果，不是 bug。

## L483 背景不平：吃星雲問題的完整解剖 + skyloop 探索 — 進行中，2026-09-06

這是「逐行 1/f 修正」那一節的延續。換到 L483（Proposal 6785，原恆星雙極流/反射
星雲）後，背景不平的問題比 Terzan 5 嚴重得多，因為視野裡有又大又亮的延展星雲。
這一輪把三種修法都在真實成品上驗證過了，結論明確但沒有乾淨的通解。

### 根因（這次徹底釘死了）

逐列 destriping（`_destripe_single_amp_1f` 的 `offset = 該列統計量`）**分不出
「這一列亮是因為 1/f offset」還是「因為延展星雲填滿這一列」**。污染偵測
`DSTRPCON`（中位數與低百分位的不對稱）量的是「少數亮點把中位數往上拉」，但
**一整列均勻塞滿星雲時統計上是對稱的，跟一整列乾淨天空長得一模一樣**，偵測器
必然失明。鐵證：F200W `jw06785001001_02105_00005_nrcb2_amp0` 這張切片整片都在
最亮的反射星雲上，`DSTRPCON=-0.056`（判定乾淨）、用 median 估計量，實際扣掉的
row offset 與該列星雲亮度 corr **+0.77**，在星雲最亮處（row~750）挖出一條水平溝
（幅度約星雲的 1.7%）。**這不是數值爆炸，是系統性吃星雲**——而且因為是系統性的
（每張都在亮處扣），dither 平均壓不掉，直接進成品變成矩形階梯。

### 三種修法在真實成品上的對照（單一 band 各重跑，不動主 pipeline）

驗證方法論（**重要，這次學到的**）：逐切片「offset↔該列亮度相關」這個 proxy
**會誤導**——它只盯「有沒有吃星雲」一種失效模式。真正的判準是**疊出成品用眼睛
看**（使用者本來就檢視成品）。proxy 說高通最好，成品圖說高通最爛。以成品為準。

1. **baseline（現行，`DESTRIPE_HIGHPASS_ROWS=0`）**：完整扣列 offset → 沒縱條紋，
   但吃星雲。弱天體 band 幾乎無感，強天體 band 矩形階梯明顯。
2. **沿 y 高通（`DESTRIPE_HIGHPASS_ROWS=7`，已否決）**：只扣列間高頻、保留低頻。
   想法是「1/f 列間不相關（高頻）、星雲高度相關（低頻）」。但**低頻裡同時裝了
   星雲亮度（不想扣）和真實的 1/f 慢漂移（想扣）**，一刀切兩個一起留下 → 在乾淨
   amp 上殘留 per-row 低頻 1/f，投影後轉成明顯**縱向條紋**（detector 座標下高通
   改的東西是純水平 per-row 結構，row-profile std 是 col 的~1000 倍；長條投影
   轉~90° 就成縱條紋）。F115W 成品實測高通版整片縱條紋，比 baseline 明顯更差。
   config 已改回 0 並在該處註解記錄原因。
3. **skyloop（`core/skyloop.py`，Stage 3.5，方向正確但未接線）**：先把疊好的
   coadd 反投影回切片、扣掉當天體模型，residual 就只剩 1/f + 雜訊，這時取**完整**
   逐列中位數當 offset → 條紋全扣（含低頻）又不吃星雲。這是唯一在原理上能同時
   拿到「梯度好 + 沒條紋」的架構，因為它不依賴「對填滿視野的天體必然失明」的
   單片列內統計。

### 各 band 結果：skyloop 效果與天體強度成反比

| Band | 天體 | baseline 吃星雲 corr | skyloop 單跑後 corr | 成品 |
|---|---|---|---|---|
| F115W | 弱寬帶 | ~0.32 | **0.17** | ✅ 消條紋（勝高通）、不吃星雲；vs baseline 進步小（本來就乾淨）|
| F200W | 強寬帶反射 | 高 | 0.46 | ⚠️ 背景幾乎沒變（改 1.06%），矩形塊還在 |
| F187N | 強窄帶 Paschen-α | **0.89** | 0.53 | ⚠️ 幾乎沒變（改 1.81%），矩形塊還在 |

skyloop 單跑對強天體不夠，因為它的模型是用「被系統性吃壞」的 baseline 切片疊的，
扣了也扣不乾淨。

### skyloop 迭代（F200W，3 輪）：全體改善但強切片過修，無單一最佳次數

迭代法：每輪都從**原始 baseline 切片**重算，只換模型（用上一輪 skyloop coadd，
模型越來越乾淨）。

| | 全體殘差 corr 中位 | amp0（那張 all-nebula）corr |
|---|---|---|
| iter1 | 0.463 | **-0.024**（≈完美修好）|
| iter2 | 0.387 | -0.204 |
| iter3 | 0.329 | -0.289（過修，負相關＝亮處加太多）|

**關鍵發現：沒有單一迭代次數對所有切片都最佳。** 強星雲的 amp0 在 iter1 就修好、
iter2/3 反而矯枉過正；全體平均要更多輪才降，但強切片已經過修。而且**矩形塊沒隨
迭代變平**——支持一個尚未驗證的假設：那些塊有相當一部分不是 destriping 吃出來的，
而是 **Stage 3 `graph_bg_matcher` 在發射填滿的場配不準造成的整塊 DC offset**
（呼應 Terzan 5 那節「待辦 #3」F187N 背景不平的兩個嫌疑點）。skyloop 只動
per-row，碰不到那個。

### 建議與待辦

- **skyloop 值得正式接成 Stage 3.5**，用 **1 輪**（iter1 就修好最糟的切片、又不
  過修，是最穩的操作點）。目前完全靠臨時腳本手動跑，`main.py` 沒接線。
  - 若要接線：位置在 `run_stage_3` 疊出第一版 coadd 之後，對每張 tweakreg 切片
    套 `refine_one_slice`（模型=該 coadd）、重疊一次。`_custom_median_coadd` 可
    直接餵校正後的切片清單，不必重跑 TweakReg。
- **剩下的矩形塊要另闢戰場查 `graph_bg_matcher`**（是不是 bg-matching 的鍋），
  這是跟 skyloop 正交的問題。
- **對齊後產品是 0 不是 NaN**（見 Stage 5 那節）：算背景統計要明確排除 0，
  `np.isfinite` 不夠。04_stage3 的 coadd 仍是 NaN，這點要看是哪一層產品。

### 目前的實驗目錄狀態（待清理，尚未動手，需使用者點頭才刪）

主 pipeline 與 `main.py` **完全沒動過**。各 band 底下多了實驗目錄：

- **F115W**：`04_stage3` = **被否決的高通版**（該換回 baseline）；`04_stage3_baseline`
  = 真 baseline；`04_stage3_skyloop` = skyloop 版
- **F187N / F200W**：`04_stage3` = 重跑的 baseline（切片+coadd）；`04_stage3_baseline`
  = 原本保存的 baseline coadd；`04_stage3_skyloop` = skyloop 單跑版；
  F200W 另有 `04_stage3_iter`（迭代 iter1~3 的 coadd）

恢復乾淨狀態＝把 F115W 的 `04_stage3` 換回 baseline 版、刪掉所有 `_baseline`
`_skyloop` `_iter` 實驗目錄。

### 遮罩式 destriping 原型驗證通過 (F200W 全 band) + 官方方法對照 — 2026-09-07

延續上面。針對「吃星雲」提出並驗證了一個修法，同時查清楚它跟官方做法的關係。

#### 提出的修法：mosaic 驅動的遮罩式 destriping

洞見：skyloop 壞在「模型振幅」(相減 -> 過扣/欠扣/迭代震盪)。但我們**不需要模型的
準確亮度，只需要它告訴我們「哪裡是天體」**。所以不要拿反投影 coadd 去『減』，而是
拿它去『遮』：逐列 offset 只從**天空像素** (非天體、非星) 算；天體填滿的列用鄰列
內插；整片天空太少的 amp 直接**跳過、信 refpix**。遮罩是二元判斷 (有沒有天體)，對
模型振幅免疫，所以沒有 skyloop 的過修問題。

全域天空門檻是關鍵：`天體 = 反投影mosaic > 全域天空 + 3σ`，全域天空從**整張
mosaic** 的低百分位估 (不能用單 amp 局部——填滿星雲的 amp 局部沒天空可參考，第一版
原型就是栽在這，改全域才生效)。

驗證 (F200W)：
- 單片極端案例 (那張 100% 星雲的 amp0)：吃星雲 corr **+0.77 → +0.04**。
- 全 band 三版對照 (忠實作法：destriping 全關疊一版 no-destripe 當共同基準與遮罩
  來源，再分別套 baseline 與 masked)：masked 的 1/f 條紋指標 = baseline (都比
  no-destripe 乾淨)、而 masked−baseline 在亮星雲帶是正的紅塊 (被吃的溝還回來了)。
  **同時做到去 1/f + 不吃星雲，且單趟確定性、無震盪。**
- 但 masked−baseline 仍是**塊狀**，再次證實矩形塊有一大部分是 Stage 3
  `graph_bg_matcher` 的鍋 (跟 destriping 正交，另一個戰場)。

邊界 (使用者追問「雲氣填滿畫面怎麼辦」)：遮罩仍假設「畫面裡有一些真天空當錨點」。
真的填滿 -> 全域門檻失效 -> 每列被遮 -> 觸發 SKIP -> 退回 refpix，**而這正是對的**
(科學像素裡沒 1/f 資訊時，refpix 是光路外的硬體參考，不需要天空)。真正能對付填滿
的是**dither** (天體固定、1/f 每次曝光隨機 -> 疊合分離)，也就是 skyloop 那條，但要
加阻尼。理想 Stage 3.5 = 依「該切片天空像素 / dither 覆蓋」自動選路：有天空用遮罩、
填滿用模型相減(+阻尼)、皆無則 SKIP 信 refpix。

#### 跟官方做法的對照 (查了 jwst 1.20.2 原始碼 + JDox)

**我們不是在發明輪子——baseline destriper 幾乎就是官方 `clean_flicker_noise` 的手工
版**，連侷限都一樣：

- 官方 1/f 處理三層：`refpix` (Detector1 預設開，參考像素、粗但不受光污染) ->
  `clean_flicker_noise` (預設關，殘留 1/f 主力) -> 塞不動時的 `fft`/NSClean。
- `clean_flicker_noise` 的 `median` 法 (`median_clean`)：`SigmaClip(n_sigma=2)` 遮源
  + `Background2D` 壓大尺度 + 逐列/欄遮罩後中位數 + `fit_by_channel` (逐 amp)。這
  **就是** baseline destriper 在做的事。其演算法**直接源自 Chris Willott 的
  `image1overf`** (CEERS 開發)。
- **官方自己承認了我們的「吃星雲」**：image1overf 的官方描述——「performs well on
  sparse star fields. **However, since it measures and subtracts the 2-D
  background, fuller fields are left oversubtracted.**」越滿的場越過扣，是公認的已知
  侷限，不是我們的 bug。
- **官方逃生口 = `user_mask` 參數** (「easiest to save the mask output from a default
  run and modify it」)。官方把「怎麼生這個 mask」留給使用者，因為 stage1 時還沒有
  mosaic。**我們的 mosaic 驅動遮罩，本質上就是這個 `user_mask` 的升級版**——用多
  曝光疊出來的圖生遮罩，比單張 source detection 更能圈住平滑延展發射。
- 填滿視野的官方備案是 `fft`/NSClean (傅立葉 + 參考像素，不靠科學像素的天空)。

官方文件連結：
- NIRCam 1/f Noise Removal Methods:
  https://jwst-docs.stsci.edu/known-issues/nircam-known-issues/nircam-1-f-noise-removal-methods
- 1/f Noise (總頁): https://jwst-docs.stsci.edu/known-issues/1-f-noise
- clean_flicker_noise pipeline 文件:
  https://jwst-pipeline.readthedocs.io/en/latest/jwst/clean_flicker_noise/main.html
- (JDox 是 JS 動態站，WebFetch 只拿得到導覽；本文內容是從搜尋摘要 + 可抓取的
  pipeline 文件查證的。)

#### 落地方向

與其自己維護 destriper，**可以評估直接改用官方 `clean_flicker_noise` + 餵 mosaic
mask (`user_mask`)**——站在官方維護的實作上，只補「用 mosaic 生更好的遮罩」這一塊。
或維持自製、把上面的「遮罩式 + 三條路自動選路」接成 Stage 3.5。兩條都比現行的盲目
逐列中位數好。

### ★ 1/f 去條紋定案：SIRS + self-blur 三層堆疊 — 已接進 pipeline，2026-09-07

經過 L483 一整輪調查 (上面幾節)，使用者在 Siril 上確認、定案成標準方法。核心
原則：**三層全部不吃星雲、不製造結構缺陷**，寧可留輕微條紋也不要吃掉延展發射。

```
1. refpix: median → SIRS       源頭, 只碰參考像素(光路外), 不可能吃星雲, 多扣~26%
2. Stage-1 逐列 destriping: 關  (舊的 image1overf 手工版, 對延展發射過扣)
3. Stage 3.5: self-blur σ64     成品前收高頻殘留, 自身模糊當場景模型(零 mismatch)
   ~500px 殘留寬起伏 = 1/f 與星雲尺度重疊的根本極限 → 留給 Siril 後製
```

#### 為什麼是這三個 (其他都試過且否決)

- **baseline (image1overf 手工版)**：對填滿星雲的 amp 必然過扣 (STScI 官方也記
  「fuller fields are left oversubtracted」)。
- **高通**：在乾淨 amp 上製造縱條紋 (低頻列 offset 含真實 1/f)。
- **masked (mosaic 遮罩)**：不吃星雲，但填滿的亮列沒天空可算、1/f 留著。
- **method E (全寬+per-amp殘差+mask)**：解了 amp 接縫 (per-amp 對延展發射會在
  星雲/天空交界跳接縫)，但沒解「亮列底下 1/f」。
- **skyloop (反投影 mosaic 相減)**：模型對不齊單張切片 (PSF 變寬+配準)，殘差被
  mismatch 主導，實測只消 ~5% 條紋、等於白做。
- **SIRS**：唯一「在源頭、用參考像素、絕對安全」的槓桿。single-rate 天空區實測
  median 0.01582 → sirs 0.01171 (−26%)。參考檔 sirskernel CRDS 快取已有。
- **self-blur**：`residual = 切片 − 高斯模糊(切片)`；`offset[列]=median(residual[列])`；
  `切片 −= offset`。σ 是條紋寬度截止 (單張實測 σ30 收61% / σ64 收83% / σ100 收89%，
  吃星雲 corr 0.40→0.44)。全寬 (拼回 4 amp) 避免 per-amp 接縫。使用者驗證 σ64
  「效果很好」。

**重要教訓**：全程「逐切片 offset↔亮度相關」與「欄中位數條紋指標」這兩個 proxy
一路低估真實效果，多次與 Siril 目視相反。**一律以使用者 Siril 目視為準。**

#### 已改動的程式碼 (main.py 這次真的動了)

- `config.py`：新增 `REFPIX_ALGORITHM="sirs"`、`DESTRIPE_STAGE1_ENABLED=False`、
  `SELFBLUR_ENABLED=True`、`SELFBLUR_SIGMA=64.0`、`SELFBLUR_MIN_ROW_PIX=30`。
- `core/pipeline12.py`：Detector1 設 `pipe1.refpix.refpix_algorithm=REFPIX_ALGORITHM`；
  `_split_rate_into_amps` 的 `_destripe_single_amp_1f` 呼叫改成依
  `DESTRIPE_STAGE1_ENABLED` 開關 (預設關)。
- `core/destripe_selfblur.py`：新模組，`run_selfblur_refine(target, task)`。
- `main.py`：步驟 C (run_stage_3) 之後、解捲積之前，加步驟 C.5 呼叫
  `run_selfblur_refine`。

#### 進度與尚未做的事 (2026-09-07 更新)

- **L483 全 6 個 band 已用新標準重跑完** (F115W/F187N/F200W/F335M/F444W/
  F444W;F470N)，成品都在各自的 `04_stage3`。F115W 先單跑驗證過端到端 (self-blur
  確實被 `main.py` 流程呼叫、成品正常無假影)，其餘 4 band 接著批次跑完。舊成品暫存
  在各 band 的 `04_stage3_OLD`(_baseline)，確認後可清。
- **destriping 側已全數修好**，但 **F187N (及其他發射填滿的窄帶) 的大尺度背景仍有
  矩形塊**。實測確認那是 **Stage 3 `graph_bg_matcher` 的逐 tile DC offset** (呼應
  N159 待辦 #3)，跟 destriping 正交，新標準沒碰。這是下一個戰場。
- **下游還是舊的**：`05_Aligned` (跨波段對齊) 與 `Output` 的 tif 是舊方法產的，
  全 band 上新標準後要重跑 `run_alignment_job.py` + 在 Siril 重出 tif 才一致。
- **deconv 這輪略過** (只重跑到 04_stage3 coadd)。要新的 05_deconv 得再對各 band
  跑一次 (main.py 的步驟 D，或 run_deconv.py)。
- 實驗目錄與 53GB trash 已清，工作區每 band 單一 `04_stage3` (+ 暫存的 `_OLD`)。

## L483 正式 NMF：RGB 連續譜＋窄波固定解混 — 2026-09-16

舊四成分 blind NMF 的 Paα、H₂、PAH、continuum 會互相交換身分，已退役。L483
現在使用固定五成分非負模型：`continuum_blue` (F115W)、`continuum_mid` (F335M)、
`continuum_red` (F444W)、`PaA_187_excess`、`H2_470_excess`；F200W 作為 Paα 附近
額外連續譜約束。Paα→F200W 與 H₂→F444W 的寬頻洩漏以 STScI Pandeia 5.0 throughput
計算後放進固定基底。

- `L483/06_NMF`：用 `starless_cropped_R_*.fits` 建立基底並投影。
- `L483/06_NMF_with_stars`：逐元素沿用相同基底，投影 `cropped_R_*.fits`；星點依
  連續譜顏色進入三個 RGB 層，不重新訓練端元。
- `scripts/run_nmf.py` 對 L483 的 `auto` 預設已切到這個模型；舊 blind 實驗必須明確
  加 `--model blind`。
- 舊四成分成品集中在 `L483/_archive/NMF_legacy/`，只供比較／回復。
- F187N 已知的 Stage 3 大尺度背景塊仍會留在 Paα excess；這不是 NMF 可解的問題。

執行方式：

```bash
# 無星正式版
jwst_env/bin/python scripts/run_nmf.py
# 相同基底投影含星版
jwst_env/bin/python scripts/run_nmf.py -p "cropped_R_*.fits" \
  -o 06_NMF_with_stars --project-with 06_NMF
```

環境整理：舊 `/tmp/jwst_*` 是 root 所有、一般帳號無法清且曾造成 memmap
`PermissionError`。`config.py` 的 coadd/PCA/NMF 暫存已改到 UID 隔離的
`/tmp/jwst_uid<uid>/{coadd,pca,nmf}`，後續不再與 root 舊檔衝突。

## 環境上的注意事項

- 本機是 WSL2，跑在使用者的 Windows 遊戲主機上，共用 CPU 與實體磁碟；`ROOT_DIR` 位於 `/mnt/c`（9p mount，會穿過 Windows 檔案系統）。使用者玩遊戲時整條管線都會變慢。
  - 因此**波段之間的耗時不能互相比較**，除非主機負載相同。F140M 是 294 分（沒在玩），F187N 是 394 分（在玩），差異來自主機競爭，不是程式退化。
- **TweakReg 參數只在 MIRI 上驗證過**（`TWEAKREG_SNR_THRESHOLD = 3.0`、`SEARCHRAD = 15.0`、`TOLERANCE = 1.5`），三個值是一起改的、沒有做消融實驗。NIRCam 短波在高星密度下用 `snr=3.0` 尚未驗證。NIRCam LW 用舊值就已經達到 0.048″，不需要改。
- **診斷對齊問題時**，把 `config.STPIPE_LOG_LEVEL` 改成 `"INFO"`。TweakReg 的 `Found N matches for 'GROUP ID: ...'` 這行是最可靠的診斷依據，平常被 `ERROR` 等級吞掉了。當初查 F1000W 星點沒對齊，就是靠這行才找到真因（某些 group 只匹配到 2 個源，低於 `minobj=5`）。
- **F2100W 的對齊無法驗證**：修正前後的星點散布都是 0.000″，分不出「完美一致」還是「TweakReg 根本沒找到東西、也沒套用任何修正」。
