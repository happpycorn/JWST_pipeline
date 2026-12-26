# N159 · JWST Proposal 5114

**目前採用第 55 版。** 雲氣用 53D，星點採全場 54F，原方向 10400 × 11616。第 56 資料夾保存這張圖的社群輸出與文案。

[專案列表](../README.md) · [管線](../../../PIPELINE.md) · [結案經驗](lessons.md) · [處理紀錄](processing.md) · [參考資料與實測](references.md)

這是影像創作流程。無星層經過相減、估補、非線性去星及色彩處理，顯示星層也已重建。測光、線比、PSF 或光譜分析請回到校準資料，保留各曝光、遮罩和誤差資訊。

## 下次打開哪一份

以下位置從 `Proposal 5114` 算起。雙擊 `00_N159_Guide/功能索引.html` 可依用途打開成品、觀測、背景試驗、雲氣、星點和封存資料。各 recipe 仍從原目錄取檔。

| 目的 | 位置 | 要留意的事 |
|---|---|---|
| 繼續修成圖 | `55_N159_Global54F/N159_55_54F.tif` | 已含星、16-bit sRGB、無損，保留此份作母檔 |
| 觀看或分享 | 同目錄的 `N159_55_54F_Q100.jpg`、`N159_55_54F_rot180_Q100.jpg` | 後者與最初截圖方向相同。兩者 8-bit、4:4:4，品質 100 仍有損 |
| 社群發文 | `56_N159_Social/N159.html`、`N159_JWST_4096.jpg`、`N159_Post_ZH.md`、`N159_Post_EN.md` | 3667 × 4096，旋轉 180°。署名、波段和曝光去重查 `verification/` |
| 決定是否調整星芒 | `55_N159_Global54F/Compare.html` | 左側 53D／V6，右側 55／54F。空白鍵切換，包含全景與 14 處局部 |
| 比較原本七個候選造型 | `54_N159_StarTrials/Compare.html` | A–G 只換中央那顆。V2 參考格連周圍星場也換了 |
| 換星層 | `53D_N159_AColorC/SL53D_stretched.fits` | 已拉伸無星 RGB，關掉 Siril 自動拉伸。不要再加一次舊星 |
| 自行降噪與 GHS | `53_N159_BandPSF/SL53A_preDN_Y.fits` | 反卷積後、降噪前的單通道工作亮度，保留負值。最終配色在拉伸後加入 |
| 換反卷積方式 | `53_N159_BandPSF/bands/`、`PSF53.fits` | 已去星的九波段，含修補權重與藍色偏移。先檢查 NaN 和覆蓋 |
| 找回偏好的舊星場 | `53E_N159_SimpleV2Stars/` | 53D 雲氣配 Simple V2 的 V4 星層，中央黃星偏小 |

## 重做第 55 版

在儲存庫根目錄用 WSL／Linux 執行，需要 g++ 和 OpenMP。資料夾由 [config.py](../../../config.py) 的 `target_folder` 尋找，封存後在 `/mnt/d/Astronomy/N159/JWST/Proposal 5114`。放在別處時加 `--data`。

```bash
jwst_env/bin/python -m targets n159 picture --crop 3424 5411 1080 768 --verify   # 中央黃星
jwst_env/bin/python -m targets n159 picture --crop 4340 4680 1200 800 --verify   # 近距離星群
jwst_env/bin/python -m targets n159 picture --verify                             # 全圖，約 3 分鐘
jwst_env/bin/python -m targets n159 picture                                      # 輸出到 ~/scratch/n159/picture
```

`--crop X Y WIDTH HEIGHT` 用未旋轉成圖左上角為原點，從 0 起算。程式仍會計算框外射入的星芒。`--verify` 只逐像素比對第 55 版 TIFF，不寫檔。輸出含 RGB16 TIFF 和兩個方向的全尺寸 JPG，資料夾必須尚未存在。

[配方](../../../targets/n159.py) 讀兩份外部輸入：

| 檔案 | 用途 |
|---|---|
| `35_N159_V5_1/source/measurements.npz` | 六波段星心、外圍與座標，共 308213 筆，包含畫面外來源 |
| `53D_N159_AColorC/SL53D_stretched.fits` | 最終無星雲氣，含色彩、亮度與方向資訊 |

54F 的亮度曲線和方向紋理原本從 `47_N159_SimpleStars/Stars47_SimpleV2_stretched.fits` 的藍白大星量出，現在存成 `Toolkit/data/star_envelope.npy` 和 `star_texture.npy`，數值與現場重算的相同。

## 驗證與備份

```bash
manifest="$PWD/Experience/Projects/n159/inputs.sha256"
(cd "/mnt/d/Astronomy/N159/JWST/Proposal 5114" && sha256sum -c "$manifest")
```

2026-12-26 程式重整後重跑全圖，120,806,400 個 RGB16 像素均與第 55 版相同。跨 CPU 或編譯器可能有浮點差異，ICC 建立時間也可能改變檔案雜湊，所以重建結果用 `--verify` 比較像素，雜湊只用來檢查原始備份。

**不要把第 33 版的清理表當作目前的刪除清單。** 只留上述兩份可重做 55，但無法重新去星、擬合或重配色。若要從更早階段重來，依 [依賴表](processing.md#重建分支與備份) 保存相關目錄。資料碟的 `00_N159_Guide/55/` 另有舊實驗程式與驗證紀錄封存，沒有打包原始觀測、成圖或第三方執行檔。

## 換天體時

可帶走的是分開驗證亮度、色差、去星殘留及星點的做法。第 55 版的星表、WCS、星芒方位、色彩係數、尺寸和參考星都屬於 N159。換天體時需重新投影、標定尺度、選代表星、測方向並重建星表。[星點模組](../../../Toolkit/starfield.py) 處理色調及拉伸，[C++ 核心](../../../Toolkit/cpp/stars.cpp) 處理星核、柔光與星芒。L483 已用同一個模組換過星芒角度和色階。改動後先比亮星和密集小星，再看縮小全景。

## 版本與資料碟索引

第 13–33 版的工作腳本、舊 `python -m n159` 入口和背景診斷程式已從目前的程式碼移除，都留在 git 標籤 `before-unify`。例如：

```bash
git show before-unify:scripts/n159_simple_v2.py
```

- `531d902` 保存第 13–33 版的 25 份原工作腳本與 HTML 模板，當時位於 `scripts/n159_*`。歷史腳本要配合同名的資料目錄、當時的工作檔和字型。
- `8830809` 建立第 55 版獨立入口、C++ 核心、依賴清單和合成測試。
- `00_N159_Guide/55/N159_recipes_13-55.zip` 保留 464 份當時的程式、模板、說明、查核表與部分小型模型資料。解壓到獨立空目錄後可用 `recipes.sha256` 查驗。封存保留相對路徑，不要直接覆蓋工作檔。它沒有取代 FITS、星表、手拉工作檔與原始曝光的備份。

最早的 `00_N159_Guide/處理筆記.md` 詳列 01–33 和手動拉伸歷史。其中 Siril 1.4.2 的 30 版 V2 無星層曾以白點 0.018、GHS 主拉 0／664.14／6、兩次微調 0.063／0.05／8 和 0.103／0.11／10、五層 HDR 及 0.40、0.30、0.20 分次增色。HISTORY 只保留部分選項和精度。要重現那次配色，務必保留原 SL。
