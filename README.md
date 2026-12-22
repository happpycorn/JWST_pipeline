# JWST imaging pipeline

這是一條針對 JWST NIRCam/MIRI 成像資料的研究型管線。它從 MAST 下載 `uncal`
曝光，執行 Stage 1/2、Gaia/TweakReg、背景匹配與分塊 mosaic，接著可做 self-blur
去條紋、解捲積、跨波段共同畫布、PCA 與 NMF。

各階段入口與操作方式見 [PIPELINE.md](PIPELINE.md)。5114 的成品、分類索引及重建從
[N159.md](N159.md) 開始。演算法的實驗歷程見 [NOTES.md](NOTES.md)。
實際執行範圍以 `pipeline_tasks.json`、每次主管線寫入目標目錄的
`_run_manifests/run_*.json`，以及對齊輸出內的 `alignment_manifest.json` 為準。

## 環境

目前部署環境是 WSL2 / Python 3.12。資料根目錄、CRDS 與暫存位置集中設定在
`config.py`，換機器或目標前應先檢查這些路徑與所有目標專屬排除條件。

```bash
python3 -m venv jwst_env
jwst_env/bin/pip install -r requirements-jwst.txt

python3 -m venv stpsf_env
stpsf_env/bin/pip install -r requirements-stpsf.txt
```

STPSF 的參考資料不包含在 repository；下載與位置說明見 `NOTES.md` 的 Stage 7
章節。CRDS 快取同樣是外部資料，不應提交到 Git。

## 安全的基本流程

先產生任務檔，再人工檢查每個波段的 `enabled`：

```bash
jwst_env/bin/python tools/scout.py --target "TARGET" --proposal 1234
jwst_env/bin/python main.py
```

`main.py` 的安全預設如下：

- 只處理 `enabled: true` 的波段；也可用 `--filters F115W F200W` 明確指定。
- 已有 Stage 3 成品時整個波段跳過，不會重複套用 self-blur。
- 解捲積預設關閉；需要時以 `scripts/run_deconv.py` 對個別成品手動執行。
- 不會自動覆寫 `05_Aligned`。要對齊必須明確加 `--align`，或使用獨立工具。
- 每次實際啟動都會保存完整任務、設定快照與逐波段結果到 `_run_manifests/`。
- `--resume-postprocess` 會修改既有 Stage 3/tweakreg 產品，只應在確定 Stage 3
  已完成但後處理尚未完成時使用。

建議把長時間的波段處理與跨波段對齊分開：

```bash
jwst_env/bin/python scripts/run_bands.py F115W F200W
jwst_env/bin/python scripts/run_alignment_job.py F115W F200W
```

跨波段階段預設只做 WCS 重投影。Stage 3 已經對 Gaia 做絕對對齊，而不同濾鏡
的亮結未必是同一批來源；實驗性的 astroalign 精修必須明確指定 `--refine`，候選
變換還必須通過位移、旋轉、尺度與匹配殘差檢查。

新的 aligned FITS 會：

- 在畫布外圍的未覆蓋區保留 `NaN`，內部空洞可能有插補值；
- 在壓縮的 `FOOTPRINT` extension 保留插補前的覆蓋資訊；
- 在 `alignment_manifest.json` 記錄精確輸入檔與執行選項；
- 若輸出目錄混有本次範圍外的舊波段，預設中止而不是留下混合資料集。

重投影試驗可用 `scripts/run_alignment_job.py --output-dir PATH` 另存新目錄。

## 測試

```bash
PYTHONDONTWRITEBYTECODE=1 jwst_env/bin/python -m unittest discover -s tests -v
```

測試使用小型合成 FITS，不會讀寫正式觀測資料。

## 已知科學限制

目前最大問題是 `core/graph_bg_matcher.py`：在延展發射填滿視野時，重疊區統計可能
把真實天體梯度解成逐 tile 的 DC offset，於成品留下矩形接縫。這與 1/f 去條紋
不同，SIRS + self-blur 不會修掉它。在這項問題完成驗證前，窄帶或強延展發射的
背景匹配結果必須以成品目視與 offset 診斷共同檢查。
