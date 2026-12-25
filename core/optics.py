"""
波段名稱與檔頭 FILTER / PUPIL 的對應：判斷一張曝光到底屬不屬於某個波段。

NIRCam 的窄帶濾鏡有一部分裝在 pupil wheel 上 (F162M、F164N、F323N、F405N、
F466N、F470N)，拍攝時 filter wheel 同時放著一片較寬的濾鏡。這種曝光的檔頭是
FILTER=F444W、PUPIL=F470N，實際通帶是 F470N。只看 FILTER 會把它當成 F444W，
而 MAST 的 filters 條件只要「其中一片」相符就回傳，查 F444W 會連
F444W;F470N 一起拿到。L483 的 F444W 成品就是這樣混進了一半 F470N。

任務檔的波段名稱沿用 MAST 寫法，意義如下：

  F444W         FILTER=F444W，pupil wheel 是 CLEAR (或沒有 PUPIL，例如 MIRI)
  F444W;F470N   兩片剛好就是這兩片，順序不拘
  F470N         單寫 pupil wheel 上的窄帶，等同於它的配對寫法
"""
import os
from collections import Counter

from astropy.io import fits

# pupil wheel 上的窄帶／中帶濾鏡。它們的通帶由自己決定，搭配的寬濾鏡只是擋光。
PUPIL_FILTERS = frozenset({"F162M", "F164N", "F323N", "F405N", "F466N", "F470N"})
_OPEN = frozenset({"", "CLEAR", "CLEARP", "NONE", "N/A"})


def _elements(*names) -> frozenset:
    """把濾鏡名稱整理成光路上的元件集合，拿掉不影響通帶的 CLEAR。"""
    parts = (p.strip().upper() for name in names if name is not None
             for p in str(name).split(";"))
    return frozenset(p for p in parts if p not in _OPEN)


def band_matches(band: str, *optics) -> bool:
    """
    光路元件是否剛好就是 band 這個波段。

    optics 可以是檔頭的 FILTER、PUPIL 兩個值，也可以是 MAST 的 filters 字串。
    """
    wanted, actual = _elements(band), _elements(*optics)
    if not wanted or not actual:
        return False
    if len(wanted) == 1 and wanted <= PUPIL_FILTERS:
        return wanted <= actual
    return wanted == actual


def _read_optics(path):
    """FILTER 與 PUPIL 寫在主檔頭，讀不到 FILTER 時回傳 None。"""
    try:
        header = fits.getheader(path, 0)
    except Exception:
        return None
    if not header.get("FILTER"):
        return None
    return header["FILTER"], header.get("PUPIL")


def select_band_files(paths, band: str, indent: str = "    ") -> list:
    """
    只留下檔頭與 band 相符的檔案。不符的檔案逐一列出並跳過，不會刪除或搬動。

    檔頭讀不到 FILTER 的檔案也跳過：無法確認波段的資料不該進疊合。
    """
    kept, skipped = [], []
    for path in paths:
        optics = _read_optics(path)
        if optics is not None and band_matches(band, *optics):
            kept.append(path)
        else:
            skipped.append((os.path.basename(path), optics))
    if skipped:
        print(f"{indent}🚫 波段檢查 [{band}]：跳過 {len(skipped)} 筆濾鏡不符的檔案"
              f" (原檔保留不動)，剩下 {len(kept)} 筆。")
        counts = Counter(optics for _, optics in skipped)
        for optics, n in counts.items():
            label = ("檔頭讀不到 FILTER" if optics is None else
                     f"FILTER={optics[0]}, PUPIL={optics[1] or '無'}")
            print(f"{indent}   {label}：{n} 筆")
            for name, found in sorted(skipped, key=lambda s: s[0]):
                if found == optics:
                    print(f"{indent}     - {name}")
    return kept
