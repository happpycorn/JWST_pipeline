#!/usr/bin/env python3
"""以 Siril 重新產生 20261130 Tree，並和舊 FITS 比對。"""

from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from regression import PIXEL_COLUMNS, SIRIL, clone, compare, manifest, pipe, stage_set, state_at, timings, write_text

ROOT = SIRIL / 'Work' / '_regress' / '20261130_tree'
OLD = SIRIL / '20261130'
NIGHT, STACK = '261130_ZS73+2600', 'Tree'
LIBRARY = 'ToupTek_ATR2600C/T10C/BIAS_G100_O50_bin1_T10C.fits'
DARK = 'DARK_180s_G100_O50_bin1_Tm10C'
DARK_SYNTH = 'DARK_180s_G100_O3647synth_bin1_Tm10C'
FLAT_SYNTH = 'BIAS_G100_O3647synth_bin1_T10C'
FLAT = 'FLAT_20261201_0009'


def prepare():
    night = ROOT / 'NGC2264' / 'Raw' / NIGHT
    common = dict(camera='ATR2600C', width_px=6224, height_px=4168, gain=100, temp_set_c=-10)
    sets = dict(
        dark=stage_set(OLD / 'Dark', night, 'Darks', 10, '.fits', kind='dark',
                       exposure_s=180, offset=50, **common),
        flat=stage_set(OLD / 'TwilightFlats_20261201_000910', night, 'Flats', 10, '.fits',
                       kind='flat', exposure_s=0.684812, offset=3647, filter='C1', **common),
        light=stage_set(OLD / 'Tree_Light', night, 'Lights/NGC2264', 30, '.fits', kind='light',
                        exposure_s=180, offset=3647, filter='C1', **common),
    )
    clone(SIRIL / 'DarkLibrary' / LIBRARY, ROOT / 'DarkLibrary' / LIBRARY)
    reason = '依 20261130/Scripts/make_offset_masters.py 從 OFFSET 50 補到 OFFSET 3647'
    masters = {
        DARK: dict(kind='dark', frames='dark'),
        DARK_SYNTH: dict(kind='dark', synth=dict(base=DARK, add_adu=3597, reason=reason)),
        'Library_bias': dict(kind='bias', library=LIBRARY),
        FLAT_SYNTH: dict(kind='flatdark', synth=dict(base='Library_bias', add_adu=3597, reason=reason)),
        FLAT: dict(kind='flat', frames='flat', calibrate_with=FLAT_SYNTH),
    }
    recipe = dict(rejection='3 3', weight='noise', framing=None, cosmetic='dark', intermediate_bits=16,
                  qc=dict(enabled=False), filter_included=False)
    manifest(night, NIGHT='261130', RIG='ZS73+2600', SITE='舊成品回歸，拍攝地點未記錄', SETS=sets,
             MASTERS=masters, LIGHTSETS=dict(tree=dict(frames='light', dark=DARK_SYNTH, flat=FLAT)),
             STACKS={STACK: dict(target='NGC2264', lightsets=['tree'], recipe=recipe)}, accept={})


def main():
    start = monotonic()
    prepare()
    result = pipe(ROOT, 'run', NIGHT, '--keep-work', *sys.argv[1:])
    if result:
        return result
    work = ROOT / 'Work' / 'NGC2264' / NIGHT / STACK / 'work'
    new_masters, old_masters = ROOT / 'NGC2264' / 'Masters' / NIGHT, OLD / 'Masters'
    matches = [compare(label, new_masters / f'{name}.fits', old_masters / f'{name}.fits')
               for label, name in [('暗場基底', DARK), ('暗場合成', DARK_SYNTH),
                                   ('平場暗場合成', FLAT_SYNTH), ('平場', FLAT)]]
    for channel in ('Ha', 'OIII'):
        matches.append(compare(f'{channel} 對齊前', work / 'stack' / f'{channel}.fits',
                               OLD / 'Work' / f'TreeHO_{channel}_unaligned.fits'))
        matches.append(compare(f'{channel} 成品',
                               ROOT / 'NGC2264' / 'Stacks' / f'{NIGHT}_{channel}_linear.fits',
                               OLD / 'Stacks' / f'Tree_{channel}.fits'))
    passed = all(same for _, same in matches)
    lines = ['# 20261130 Tree Ha／OIII 回歸', '',
             '舊來源為 `20261130/Scripts`、`20261130/Masters`、`20261130/Work` 與 `20261130/Stacks`。'
             '舊 run2、run5、hoo_Tree 日誌記錄 Siril 1.4.5。', '',
             '依舊腳本使用 +3597 ADU、T10C 偏壓檔、無 sigma 的 `-cc=dark`、16 位元光場中間檔及 32 位元疊合。'
             '各通道套用 Siril 預設 framing，使用雜訊加權與 `rej 3 3`。最後以 Ha 第 1 幀為參考，'
             '使用 `register` 和 `seqapplyreg -framing=current` 對齊。', '',
             *PIXEL_COLUMNS, *(row for row, _ in matches), '',
             '像素值使用 Siril 正規化浮點值（ADU／65535）。相對差以舊圖非零像素的絕對值為分母。', '',
             '全數相同，無差異需追查。' if passed else '有像素差異，需從第一項不同的階段繼續追查。', '',
             *timings(state_at(ROOT, 'NGC2264', NIGHT, STACK)), '', f'本次執行與比對合計 {monotonic() - start:.2f} 秒。', '']
    write_text(ROOT / 'REGRESSION.md', '\n'.join(lines))
    return int(not passed)


if __name__ == '__main__':
    sys.exit(main())
