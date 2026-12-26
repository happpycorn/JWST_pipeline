"""從 Siril 存回的 FITS 匯入解星座標與像素尺度。"""

from math import hypot, isfinite
from pathlib import Path

from .rigs import CAMERAS, COMMON_POINTINGS, OPTICS, RIGS

from . import limits, siril
from .checks import check
from .fitsio import read_header
from .headers import number
from .targets import field_targets, match_target


def read_solution(path):
    header, _ = read_header(path)
    ra, dec = (number(header.get(key)) for key in ('CRVAL1', 'CRVAL2'))
    if (ra is None or dec is None or not 0 <= ra < 360 or not -90 <= dec <= 90 or
            not str(header.get('CTYPE1', '')).startswith('RA---') or
            not str(header.get('CTYPE2', '')).startswith('DEC--') or
            any(str(header.get(key, 'deg')).lower() != 'deg' for key in ('CUNIT1', 'CUNIT2')) or
            str(header.get('RADESYS', header.get('RADECSYS', 'ICRS'))).upper() not in {'ICRS', 'FK5'} or
            number(header.get('EQUINOX', 2000)) != 2000):
        raise ValueError('解星存檔的 WCS 須為 J2000 赤道座標（十進位度），請確認座標系、單位與正負號。')
    matrix = [number(header.get(f'CD{row}_{column}')) for row in (1, 2) for column in (1, 2)]
    if all(value is None for value in matrix):
        matrix = []
        for row in (1, 2):
            step = number(header.get(f'CDELT{row}'))
            for column in (1, 2):
                element = number(header.get(f'PC{row}_{column}', int(row == column)))
                matrix.append(step * element if step is not None and element is not None else None)
    if None in matrix or matrix[0] * matrix[3] == matrix[1] * matrix[2]:
        raise ValueError('解星存檔缺有效的 CD 或 PC／CDELT 像素尺度矩陣（度／px）。')
    x = 3600 * hypot(matrix[0], matrix[2])
    y = 3600 * hypot(matrix[1], matrix[3])
    if not all(isfinite(value) and value > 0 for value in (x, y)):
        raise ValueError('解星存檔的像素尺度無效，請確認 WCS 單位為度／px。')
    width, height = header['NAXIS1'], header['NAXIS2']
    return dict(ra_deg=ra, dec_deg=dec, coordinate_system='J2000', pixel_scale_arcsec_px=(x + y) / 2,
                pixel_scale_x_arcsec_px=x, pixel_scale_y_arcsec_px=y, width_px=width, height_px=height,
                matrix_deg_px=matrix, reference_px=[number(header.get('CRPIX1')) or (width + 1) / 2,
                                                    number(header.get('CRPIX2')) or (height + 1) / 2])


def candidates(group, header):
    camera = CAMERAS.get(group['camera'], {})
    names = [group['rig']] if group['rig'] else [name for name, rig in RIGS.items() if rig['camera'] == group['camera']]
    pixel = camera.get('pixel_um')
    binning = group['named_bins'] or 1
    for name in names or [None]:
        rig = RIGS.get(name, {})
        focal = OPTICS.get(rig.get('optics'), {}).get('focallen_mm') or number(header.get('FOCALLEN'))
        yield name, focal, pixel * binning if pixel else number(header.get('XPIXSZ'))


def seed_positions(group, groups, choices, targets):
    seeds = []
    if group['pointing']:
        point = group['pointing']
        seeds.append((point['ra_deg'], point['dec_deg'], '本組 FITS 指向'))
    for other in groups:
        if other is group or group['night'] is None or other['night'] != group['night']:
            continue
        position = other.get('plate_solution') or other.get('pointing')
        if position and other['target']:
            seeds.append((position['ra_deg'], position['dec_deg'], f'同晚的 {other["id"]}'))
    by_name = {target['name']: target for target in targets}
    for name, _, _ in choices:
        for entry in COMMON_POINTINGS.get(name, ()):
            if isinstance(entry, str):
                if target := by_name.get(entry):
                    seeds.append((target['ra_deg'], target['dec_deg'], entry))
            else:
                seeds.append((*entry, f'{name} 登記構圖'))
    used = set()
    for ra, dec, origin in seeds:
        if (ra, dec) not in used:
            used.add((ra, dec))
            yield ra, dec, origin


def solve_group(group, groups, folder, targets, catalog):
    frame = group['frames'][len(group['frames']) // 2]
    source = Path(frame['path'])
    if group['format'] == 'raw':
        sampled = next((sample['fits_path'] for sample in group['measurement'].get('samples', [])
                        if sample['path'] == frame['path']), None)
        source = Path(sampled) if sampled else siril.convert_samples([frame], folder / 'converted')[frame['path']]
    folder.mkdir(parents=True, exist_ok=True)
    image = folder / ('frame' + source.suffix.lower())
    image.symlink_to(source)
    header, _ = read_header(source)
    choices = list(candidates(group, header))
    attempts = group.setdefault('plate_attempts', [])

    def attempt(choice, seed):
        rig, focal, pixel = choice
        index = len(attempts) + 1
        output = folder / f'solved_{index:02d}.fits'
        log = folder / f'solve_{index:02d}.log'
        parameters = ['-force', '-noflip', '-downscale']
        if focal and pixel:
            parameters.extend([f'-focal={focal:g}', f'-pixelsize={pixel:g}'])
        if seed is None:
            parameters.extend(['-localasnet', '-blindpos'])
            if not (focal and pixel):
                parameters.append('-blindres')
        else:
            parameters[:0] = [f'{seed[0]:.8f}', f'{seed[1]:+.8f}']
        detail = dict(method='Astrometry.net 盲解' if seed is None else 'Siril 帶初始指向解星',
                      rig=rig, focal_mm=focal, pixel_um=pixel, log=str(log))
        if seed is not None:
            detail['seed'] = dict(ra_deg=seed[0], dec_deg=seed[1], coordinate_system='J2000', source=seed[2])
        attempts.append(detail)
        try:
            commands = [f'load {siril.path_arg(image)}', 'platesolve ' + ' '.join(parameters),
                        f'save {siril.path_arg(output)}', 'close']
            code, transcript = siril.run_script(commands, folder, log, limits.SIRIL_SOLVE_TIMEOUT_S)
            siril.require_success(code, transcript, log)
            solution = read_solution(output)
        except (OSError, ValueError) as exc:
            detail['error'] = str(exc)
            return None
        return dict(solution, source=detail['method'], sample_path=frame['path'], fits_path=str(output), tested_rig=rig)

    # 各指向都試該相機的候選光學。缺 solve-field 時其餘候選也無法執行盲解。
    for choice in choices:
        if solution := attempt(choice, None):
            return solution
        if 'local astrometry.net solver was not found' in attempts[-1].get('error', ''):
            break
    for seed in seed_positions(group, groups, choices, [*catalog, *targets]):
        for choice in choices:
            if solution := attempt(choice, seed):
                return solution
    return None


def solve_groups(groups, output, targets, catalog, results):
    for index, group in enumerate(groups, 1):
        if group['kind'] != 'light' or group['target']:
            continue
        gid = group['id']
        if group['format'] == 'raw' and not group['measurement'].get('samples'):
            group['plate_problem'] = '光場的抽樣 FITS 尚未成功匯入，請先修正轉檔'
            continue
        try:
            solution = solve_group(group, groups, output / 'solve' / f'g_{index:03d}', targets, catalog)
        except (OSError, ValueError) as exc:
            group['plate_problem'] = f'解星輸入準備失敗（{exc}）'
            continue
        if not solution:
            attempts = group.get('plate_attempts', [])
            group['plate_problem'] = f'Siril 嘗試解星 {len(attempts)} 次均未取得有效的 WCS，請確認目標或提供 J2000 指向'
            if any('local astrometry.net solver was not found' in item.get('error', '') for item in attempts):
                group['plate_problem'] += '；本機缺少 Astrometry.net 的 solve-field'
            continue
        group['plate_solution'] = solution
        ra, dec = solution['ra_deg'], solution['dec_deg']
        scale = solution['pixel_scale_arcsec_px']
        matched = match_target(ra, dec, targets, catalog)
        group['target_match'] = matched
        group['target'] = matched['name'] if matched else None
        if not matched:
            group['plate_problem'] = '已取得解星座標，但 J2000 星表比對半徑內找不到目標'
            group['field_targets'] = field_targets(solution, catalog)
        check(results, 'OK', 'platesolve', f'{gid} 解星中心（J2000，十進位度）{ra:.6f}°、{dec:+.6f}°，'
              f'像素尺度 {scale:.4f} 角秒／px。', groups=[gid])
        tested = solution['tested_rig']
        native = RIGS.get(tested, {}).get('native_scale_arcsec_px')
        if native:
            expected = native * (group['named_bins'] or 1)
            delta = abs(scale - expected) / expected
            if delta > limits.SOLVE_SCALE_TOL_FRAC:
                check(results, 'WARN', 'platesolve_scale', f'光學組合可能辨識錯誤。{gid} 實測 {scale:.4f} 角秒／px，'
                      f'{tested} 預期 {expected:.4f} 角秒／px，相差 {delta:.1%}（門檻 {limits.SOLVE_SCALE_TOL_FRAC:.0%}）。',
                      groups=[gid], expected_arcsec_px=expected, difference_fraction=delta)
        if not group['rig']:
            compatible = [name for name, rig in RIGS.items() if rig['camera'] == group['camera']
                          and (native := rig['native_scale_arcsec_px'])
                          and abs(scale / (native * (group['named_bins'] or 1)) - 1) <= limits.SOLVE_SCALE_TOL_FRAC]
            if len(compatible) == 1:
                group['rig'] = compatible[0]
