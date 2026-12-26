# telescopes/backyard

個人／業餘地基相機（ToupTek FITS、Canon CR2、Sony ARW、iPhone DNG）的 Siril 夜間盤點、防呆檢查與線性疊合模組。原本的詳細設計紀錄見 [DESIGN.md](DESIGN.md)。

與 `astro-pipeline` 統一採用「先目標、頂層直放」資料目錄：

```text
<ASTRO_ROOT>/                  預設 macOS: ~/Documents/Siril
  <目標>/
    target.json
    Raw/<YYMMDD>_<器材>/       night.py、Lights/<目標>/、Darks/、Flats/、FlatDarks/、Biases/、Unsorted/
    Masters/<YYMMDD>_<器材>/   該目標使用的主校正檔（跨目標暗場在 DarkLibrary/）
    Stacks/                    線性 FITS、報告 .md、逐幀表 _frames.csv、preview/
  DarkLibrary/                 冷凍相機共用暗場庫
  Work/                        中間檔與 move_journal.jsonl，隨時可 clean
```

Siril 的路徑不接受空白等字元。目標名稱含這類字元時（例如 `Heart Nebula`），`Work/` 底下改用 `Heart_Nebula_<雜湊>`，其他資料夾維持原名。指令裡請加引號：`run "Heart Nebula/<晚>"`。

多目標共用同一晚的校正檔時，搬移階段會將光場分入各自 `<目標>/Raw/<晚>/`。校正檔搬到第一個用到它的目標，沒有目標用到的留在主目標。兩個以上目標共用的平場／暗場以 APFS copy-on-write clone（`cp -c`）分發給各目標（非 APFS 則退回 `shutil.copy2`），確保每個目標處理完都能整包搬去封存碟。

## 指令

```sh
python -m telescopes.backyard ingest <原始檔資料夾>
python -m telescopes.backyard answer <盤點資料夾> Q001=C1 Q002=中央大學
python -m telescopes.backyard move <盤點資料夾> [--dry-run]
python -m telescopes.backyard unmove <批次編號>
python -m telescopes.backyard status [<目標>/<YYMMDD>_<器材>]
python -m telescopes.backyard run <目標>/<YYMMDD>_<器材> [--stack <編號>] [--until qc] [--keep-work]
python -m telescopes.backyard clean <目標>/<YYMMDD>_<器材> [--yes]
python -m telescopes.backyard test
```

亦可使用同目錄下的 `./pipe` wrapper（會自動尋找有 `numpy` 的 Homebrew Python 或 `python3`）。

## 環境變數

- `ASTRO_ROOT`：資料根目錄（macOS 預設 `~/Documents/Siril`）
- `PIPE_ROOT`：暫時換一個資料根目錄，兩者都設定時優先
- `PIPE_SIRIL`：Siril CLI 執行檔路徑（預設 `/Applications/Siril.app/Contents/MacOS/siril-cli`）

## 測試

本模組只相依 Python 標準庫與 `numpy`（不載入 `jwst`、`hst`、`astropy`、`scipy`、`cv2`）：

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests/backyard -v
```
