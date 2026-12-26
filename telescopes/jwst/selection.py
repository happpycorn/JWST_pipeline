"""哪些曝光該進疊合：依目標排除 tile、裁切 Dec 範圍、剔除壞檔。

規則寫在 targets/<name>.py 的 SELECTION，沒有寫的目標用這裡的預設值。下載、
Stage 3 與 self-blur 重疊合都走同一份規則，前一步排除的檔案不會在下一步又被放
回來。

換目標時不必再改設定檔。以前這些值放在 config.py，Dec 範圍忘記改回來的話，
每一個曝光都會被濾掉、一張圖都跑不出來。

例子，Terzan 5 用過的規則。整個 mosaic 沿 Dec 是三塊互不相連的 dither 群，只有
中間那塊蓋到星團核心；另外有一個 visit 的 nrcb1 與 nrcb3 背景擬合異常：

    SELECTION = Selection(
        dec_range=(-24.80403, -24.75969),
        exclude_files=(("jw05502004001", "nrcb1"), ("jw05502004001", "nrcb3")),
    )
"""

import importlib
import os
import pkgutil
from dataclasses import dataclass
from pathlib import Path

from astropy.io import fits

from telescopes.jwst.optics import select_band_files


@dataclass(frozen=True)
class Selection:
    """一個目標的挑檔規則。"""

    # target 名稱的子字串，忽略大小寫。下載時比對 MAST 的 target_name，疊合時比對
    # 檔頭的 TARGPROP。OFF-FIELD 是背景校準空場，不是目標本體。
    exclude_targets: tuple = ("OFF-FIELD",)
    # 曝光指向的 Dec 範圍 (度)。None 代表不裁切。
    dec_range: tuple | None = None
    # 每個元素是一組子字串，檔名全部包含才算命中。
    exclude_files: tuple = ()

    def drops_target(self, name) -> bool:
        name = str(name).upper()
        return any(sub.upper() in name for sub in self.exclude_targets)

    def drops_file(self, path) -> bool:
        name = os.path.basename(path)
        return any(all(part in name for part in pattern) for pattern in self.exclude_files)

    def drops_pointing(self, path) -> bool:
        if not self.dec_range:
            return False
        dec = _exposure_dec(path)
        return dec is None or not self.dec_range[0] <= dec <= self.dec_range[1]


def for_target(target: str) -> Selection:
    """依任務檔的 target 找規則：它是某個 targets 模組 FOLDER 裡的一層資料夾名稱。

    模組匯入失敗時直接拋出例外，不會悄悄改用預設規則。
    """
    import targets

    for module in pkgutil.iter_modules(targets.__path__):
        if module.name.startswith("_"):
            continue
        recipe = importlib.import_module(f"targets.{module.name}")
        if target in Path(getattr(recipe, "FOLDER", "")).parts:
            return getattr(recipe, "SELECTION", Selection())
    return Selection()


def _exposure_dec(path) -> float | None:
    """這次曝光實際指向的 Dec：SCI 表頭的 DEC_REF，缺的話退回 CRVAL2。"""
    try:
        with fits.open(path) as hdul:
            header = hdul["SCI"].header if "SCI" in hdul else hdul[1].header
            return header.get("DEC_REF") or header.get("CRVAL2")
    except Exception:
        return None


def _target_name(path) -> str:
    try:
        return str(fits.getheader(path, 0).get("TARGPROP", ""))
    except Exception:
        return ""


def drop_other_targets(files: list, rules: Selection) -> list:
    """依檔頭 TARGPROP 拿掉不要的 target 或 tile。"""
    if not rules.exclude_targets:
        return files
    kept = [f for f in files if not rules.drops_target(_target_name(f))]
    if len(kept) < len(files):
        print(
            f"    🧹 依排除清單 {list(rules.exclude_targets)} 過濾掉 {len(files) - len(kept)} 筆檔案。"
        )
    return kept


def drop_crop_and_bad(files: list, rules: Selection) -> list:
    """拿掉已知壞檔，再拿掉裁切範圍外的曝光。"""
    good = [f for f in files if not rules.drops_file(f)]
    kept = [f for f in good if not rules.drops_pointing(f)]
    if len(kept) < len(files):
        print(
            f"    🧹 空間裁切/壞資料排除：跳過 {len(good) - len(kept)} 筆裁切區外的曝光、"
            f"{len(files) - len(good)} 筆命中 {list(rules.exclude_files)} 的檔案，"
            f"剩下 {len(kept)} 筆。"
        )
    return kept


def stack_inputs(files: list, band: str, rules: Selection) -> list:
    """真正該疊進 band 成品的檔案。所有會疊合切片的步驟都要用這一個入口。"""
    kept = select_band_files(files, band)
    kept = drop_other_targets(kept, rules)
    return drop_crop_and_bad(kept, rules)
