# IC 2163 + NGC 2207 的 HST 紀錄

[目標首頁](../README.md) · [輸入清單](../../../../telescopes/hst/manifests/ic2163.csv) · [資料驗證](README.md#重跑)

## 2026-12-22 · 從既有 V0 開始

觀測目錄 `ROOT_DIR/IC 2163 + NGC 2207` 保持原位。下列相對路徑皆從此處起算。

| 相對位置 | 已有資料 |
|---|---|
| `00_MAST/hst_selection.csv`、`00_MAST/hst_status.json` | 本專案 inputs.csv 的來源，合計 85 個檔案，6,388,191,360 bytes |
| `HST/WFPC2/6483/` | F336W、F439W、F555W、F814W，各含 12 張 FLT 和 3 張 DRZ |
| `HST/ACS_HRC/10272/` | 8 張 FLT，位於兩核之間 |
| `HST/WFC3_UVIS/` | 計畫 13029、13787、16239、17731 的 17 張 FLC，僅局部覆蓋 |
| `HST/WFPC2/6483/05_HAP_baseline/` | V0 的 inputs.json、display.json、MAST_logs、recipe、四個 FITS 格網和 PNG |
| `00_MAST/checks_20261222/` | 視野與跨波段配準抽查程式及紀錄 |

## 對照和現象

STScI HAP 單次觀測 DRZ 使用 AstroDrizzle 3.11.0、localmin、median、square、pixfrac 1.0。原始單幅以 SCI、WHT、CTX 存檔。請對照 DRIZPARS 指向的日誌與 D001OUUN，避免因 SCI 的 BUNIT 寫 counts 而對 cps 產品再次除以曝光時間。

本機 V0 從 DRZ 做權重合成。裁切 5040 × 2220，0.05″/px，中心 (94.10239677°, −21.37462767°)，在北上東左圖中長邊往右上 21°。四波段共同有效 11,188,154 / 11,188,800。紅綠藍分別使用 F814W、F555W、F439W，F336W 另看。比較後續版本時固定 V0 的 display.json 數值。

- F555W 第二指向的單幅 DRZ 已出現方形亮度差，與權重變化位置相符。權重圖本身不能判定成因。
- F336W 相對 F555W 的亮點偏移在 01、02、03 約為 9.09、1.45、0.33 個輸出像素。01 改用 F439W 分左右兩半檢查，偏移約 9.29 和 9.34 像素。**已解決：**V6 的分組定位修正了這個位移，修正後與 F555W 的中位差約 0.5 像素。

## V1 已完成

[重跑、控制試驗與跨指向測量](V1.md) 使用 HST/WFPC2/6483/06_V1_F555W/，保留 V0。另有 [8 份 HAP FLT](../../../../telescopes/hst/manifests/ic2163_hap.csv)，原先 85 份檔案清單不變。

[V2 相對背景試驗](V2.md) 用第三指向檢查第二指向的晶片接縫。

[V3 合併前匹配](V3.md) 已重跑三個指向，含時機對照與空間驗證。

[PC1 與 WF 解析度、SNR 及邊緣量測](quality.md) 使用 V3 的三個指向。

[V4 巡天背景、暗邊與解析度試驗](V4.md) 比較 V3 和五種處理。

[V5 SkyMapper 相對背景、WFC3 缺口與六張額外曝光的視野](V5.md)

[V6 跨相機同濾鏡合成](V6.md) 完成七個波段，17731 因星軌另存。

[V7 局部解析度與藍光接縫試驗](V7.md) 保留 V6 作主版本。

[V8 背景與 V9 解析度](V8-V9.md) 建議 BVI 使用 V9 的 0.205″ 匹配，F336W 保留 V8 的模糊量。另存 0.230″ 與局部修邊預覽。

[V10 F336W](V10.md) 從 PC1 的宇宙射線剔除重試，另存未降噪、平衡與輕降噪版本。其他波段不變。

[V11 F439W](V11.md) 比較放寬剔除與原遮罩，建議配色版保留原遮罩，修邊降噪後恢復旋臂大尺度亮度。

V12 換成桌布用的寬構圖，`v12_clean` 再清掉短曝光疊圖裡剩下的宇宙射線。桌布用的就是這兩份。

## 重跑

採用的步驟在 [_ic2163_hst.py](../../../../targets/_ic2163_hst.py)，用 HST 自己的環境執行。DrizzlePac 會綁定套件版本，所以沒有和 JWST 的環境合併。

```bash
~/HST/hst_env/bin/python -m telescopes.hst ic2163                                     # 列出步驟
~/HST/hst_env/bin/python -m telescopes.hst ic2163 check                               # 核對 85 + 8 個輸入檔
~/HST/hst_env/bin/python -m telescopes.hst ic2163 matched F439W --saved ~/HST/outputs  # 只重做一步，缺的輸入讀舊成品
```

重建環境：

```bash
cd ~/HST && uv venv --python 3.12.13 hst_env && uv pip sync --python hst_env/bin/python ~/JWST/requirements-hst.txt
```

V1 到 V5 的試驗、品質檢查和比較頁沒有搬進新程式。原檔在 `~/HST` 的 git 標籤 `before-unify`，數字保留在本頁連到的各版紀錄。
