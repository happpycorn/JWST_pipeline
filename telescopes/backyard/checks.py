"""盤點的標頭比對與抽樣檢查。"""

from collections import defaultdict
from pathlib import Path
from statistics import median

from .rigs import CAMERAS, PEDESTAL_OFFSET_ADU

from . import limits, measure


def check(results, status, code, message, *, groups=(), **details):
    groups = list(groups)
    identity = '.'.join([code, *sorted(groups)])
    if details.get('path'):
        identity += '.' + Path(details['path']).name
    results.append(dict(id=identity, status=status, code=code, message=message, groups=groups, **details))


def display(value):
    if value is None:
        return '未記錄'
    if isinstance(value, (list, tuple)):
        return ' × '.join(map(str, value))
    return str(value)


def ranges(frames):
    folders = defaultdict(list)
    for frame in frames:
        path = Path(frame['path'])
        folders[str(path.parent)].append(path.name)
    return [dict(folder=folder, first=min(names), last=max(names), count=len(names))
            for folder, names in sorted(folders.items())]


def format_ranges(items):
    return '、'.join(f"{Path(item['folder']).name}：{item['first']} 至 {item['last']}（{item['count']} 張）"
                    for item in items)


def settings_check(results, frames, label, fields, *, scope, groups=()):
    for field, name, unit in fields:
        values = defaultdict(list)
        for frame in frames:
            values[frame['meta'][field]].append(frame)
        known = [value for value in values if value is not None]
        if len(values) < 2:
            continue
        if field == 'exposure_s' and len(known) == len(values):
            low, high = min(known), max(known)
            if limits.exposure_matches(low, high):
                continue
        cause = '曝光單位是否把毫秒當成秒，或混入試拍？' if field == 'exposure_s' else '是不是拍到一半改了設定？'
        details = [dict(value=value, ranges=ranges(files))
                   for value, files in sorted(values.items(), key=lambda entry: (entry[0] is None, entry[0]))]
        description = '；'.join(f"{display(item['value'])}{unit if item['value'] is not None else ''} "
                              f"{format_ranges(item['ranges'])}" for item in details)
        check(results, 'WARN', 'settings_changed', f'{cause}{label} 的 {name} 不一致。{description}。',
              groups=groups, scope=scope, field=field, unit=unit.strip(), values=details)


def header_checks(results, frames, groups):
    folders = defaultdict(list)
    for frame in frames:
        folders[str(Path(frame['path']).parent)].append(frame)
    settings = [('offset', 'OFFSET', '（相機刻度）'), ('gain', 'GAIN', '（相機刻度）'),
                ('iso', 'ISO', '（感光度）'), ('xbinning', 'XBINNING', '（倍）'),
                ('exposure_s', '曝光', ' 秒')]
    for folder, members in sorted(folders.items()):
        before = len(results)
        settings_check(results, members, folder, settings, scope='folder',
                       groups=sorted({frame['group'] for frame in members}))
        if len(results) == before:
            check(results, 'OK', 'folder_settings', f'{folder} 已記錄的曝光、GAIN、ISO、OFFSET、XBINNING 無超出門檻的差異。')

    # 同一相機的一晚內若跨資料夾更動 OFFSET，連較早補拍的校正檔一起列出供配對。
    by_camera = defaultdict(list)
    for frame in frames:
        if frame['camera']:
            by_camera[frame['camera']].append(frame)
    assigned_night = {group['id']: group['night'] for group in groups}
    for camera, members in sorted(by_camera.items()):
        light_nights = {frame['night'] for frame in members if frame['kind'] == 'light'}
        for night in sorted(light_nights, key=lambda value: value or ''):
            session = [frame for frame in members if assigned_night[frame['group']] == night]
            if len({Path(frame['path']).parent for frame in session}) > 1:
                settings_check(results, session, f'{camera} 晚 {night or "待填"} 的光場與校正檔',
                               settings[:1], scope='night', groups=sorted({frame['group'] for frame in session}))

    by_target = defaultdict(list)
    for group in groups:
        span = group['exposure_range_s']
        if span and span[0] != span[1]:
            check(results, 'OK', 'exposure_group',
                  f'{group["id"]} 有 {group["count"]} 張，曝光 {span[0]:g}–{span[1]:g} 秒，'
                  f'在 {limits.EXPOSURE_TOL_FRAC:.0%} 容許差內。', groups=[group['id']])
        if group['kind'] == 'light':
            identity = group['target'] or tuple(group['folders'])
            by_target[group['night'], group['rig'], group['camera'], identity].append(group)
    for key, related in by_target.items():
        settings = {(item['settings']['gain'], item['settings']['iso']) for item in related}
        exposures = {item['settings']['exposure_s'] for item in related}
        changed_exposure = len(exposures) > 1 and (
            None in exposures or not limits.exposure_matches(min(exposures), max(exposures)))
        if len(settings) > 1 or changed_exposure:
            ids = [item['id'] for item in related]
            check(results, 'WARN', 'mixed_light_settings',
                  f'是不是換了 GAIN、ISO 或曝光時間？{key[-1]} 已拆為 {", ".join(ids)}，'
                  '不能放在同一個使用 noise 加權的 stack。', groups=ids)

    darks = defaultdict(list)
    for group in groups:
        if group['kind'] == 'dark':
            darks[group['camera']].append(group)
    for light in (group for group in groups if group['kind'] == 'light'):
        camera = CAMERAS.get(light['camera'], {})
        if not camera.get('cooled'):
            continue
        available = [dark for dark in darks[light['camera']] if temperature(dark) is not None]
        candidates = [dark for dark in available if same_settings(light, dark)]
        compatible = bool(candidates)
        if not candidates:
            candidates = [dark for dark in available if dark['night'] == light['night']] or available
        light_temp = temperature(light)
        compared = False
        for dark in candidates:
            if light_temp is None:
                continue
            dark_temp = temperature(dark)
            compared = True
            delta = abs(light_temp - dark_temp)
            status = 'WARN' if delta > limits.TEMP_MATCH_C else 'OK'
            message = ('冷卻設定值應填 SET-TEMP，請確認是否拿不同設定溫度的暗場配對。'
                       if status == 'WARN' else '')
            context = '（同設定）' if compatible else '（其餘校正設定請見盤點表）'
            check(results, status, 'temperature_match',
                  f'{message}{light["id"]} 光場和 {dark["id"]} 暗場{context}的 CCD-TEMP 中位數分別為 '
                  f'{light_temp:g} °C、{dark_temp:g} °C，相差 {delta:g} °C（門檻 {limits.TEMP_MATCH_C} °C）。',
                  groups=[light['id'], dark['id']], light_temp_c=light_temp, dark_temp_c=dark_temp,
                  delta_c=delta, matching_settings=compatible)
        if not compared:
            check(results, 'WARN', 'temperature_unmeasured',
                  f'請確認暗場的拍攝設定與 CCD-TEMP 標頭。{light["id"]} 缺有 CCD-TEMP 的暗場或光場資料，'
                  '無法比對實測溫度。', groups=[light['id']])


def same_settings(a, b, *, exposure=True):
    if a['camera'] is None or a['camera'] != b['camera']:
        return False
    keys = ('gain', 'iso', 'offset', 'xbinning', 'width', 'height')
    if any(a['settings'][key] != b['settings'][key] for key in keys):
        return False
    settings = a['settings']
    return (settings['gain'] is not None or settings['iso'] is not None) and all(
        settings[key] is not None for key in ('offset', 'xbinning', 'width', 'height')
    ) and (not exposure or limits.exposure_ranges_match(a['exposure_range_s'], b['exposure_range_s']))


def temperature(group):
    readings = [frame['meta']['ccd_temp_c'] for frame in group['frames'] if frame['meta']['ccd_temp_c'] is not None]
    return median(readings) if readings else None


def pedestal(camera, offset):
    if 'pedestal_by_offset' not in camera:
        return camera.get('black'), '器材登記值'
    if offset is None:
        return None, None
    if offset in camera['pedestal_by_offset']:
        return camera['pedestal_by_offset'][offset], 'OFFSET 實測對照值'
    return offset + PEDESTAL_OFFSET_ADU, f'估計值（OFFSET + {PEDESTAL_OFFSET_ADU} ADU）'


def measure_groups(results, groups):
    measure_fits_groups(results, groups)
    for group in groups:
        if group['measurement'].get('median_adu') is not None:
            pixel_checks(results, group, groups)


def measure_fits_groups(results, groups):
    for group in groups:
        if group['format'] == 'raw':
            continue
        gid = group['id']
        fits = [frame for frame in group['frames'] if frame['format'] == 'fits']
        camera = CAMERAS.get(group['camera'], {})
        settings = group['settings']
        bottom, source = pedestal(camera, settings['offset'])
        group['measurement'] = dict(expected_pedestal_adu=bottom, pedestal_source=source)
        samples = []
        for frame in measure.sample_frames(fits):
            try:
                sample = measure.pixel_stats(frame['path'], camera.get('white'), central=group['kind'] == 'flat')
                samples.append(dict(sample, path=frame['path']))
            except (OSError, ValueError, TypeError, OverflowError) as exc:
                check(results, 'STOP', 'pixel_read',
                      f'FITS 像素可能未複製完整。{frame["path"]} 讀取失敗（{exc}）。', groups=[gid])
        group['measurement'].update(measure.summarize(samples))
        if not samples:
            continue
        width, height = samples[0]['width'], samples[0]['height']
        binning = settings['xbinning']
        if camera and binning is not None:
            expected = ((camera['width'] // binning, camera['height'] // binning)
                        if type(binning) is int and binning > 0 else None)
            if (width, height) != expected:
                actual = measure.inferred_binning(width, height, camera)
                guess = f'，由尺寸推算實際 binning 約 {actual}×{actual}' if actual else '，尺寸無法推算整數 binning'
                check(results, 'STOP', 'binning_mismatch',
                      f'標頭的 XBINNING 可能是錯的。{gid} 實測 {width}×{height} px，'
                      f'標頭為 {binning} 倍，預期 {display(expected)} px{guess}。',
                      groups=[gid], inferred_binning=actual, width_px=width, height_px=height)
            else:
                check(results, 'OK', 'binning_match', f'{gid} 實測 {width}×{height} px，符合 {binning} 倍 binning。', groups=[gid])
        else:
            check(results, 'WARN', 'binning_unverified',
                  f'請確認相機登記或 XBINNING 標頭。{gid} 實測 {width}×{height} px，無法比對預期尺寸。', groups=[gid])

def pixel_checks(results, group, groups):
    gid, kind = group['id'], group['kind']
    camera = CAMERAS.get(group['camera'], {})
    data = group['measurement']
    bottom = data['expected_pedestal_adu']
    measured = data['median_adu']
    normalized = '' if data['median_normalized'] is None else f'（Siril 正規化 {data["median_normalized"]:.6f}）'
    if kind in {'dark', 'bias'}:
        if bottom is None:
            check(results, 'WARN', 'pedestal_unverified',
                  f'請確認 OFFSET 標頭或相機的黑位登記。{gid} 實測 {measured:g} ADU{normalized}，無法比對預期底值。',
                  groups=[gid])
        else:
            delta = abs(measured - bottom)
            tolerance = limits.DARK_MAX_ABOVE_BLACK if group['format'] == 'raw' else limits.PEDESTAL_TOL_ADU
            status = 'STOP' if delta > tolerance else 'OK'
            cause = ('請確認相機原生 ADU 與黑位。' if group['format'] == 'raw' else
                     'OFFSET 是否寫錯，或這組暗場是否用別的 OFFSET 拍攝？') if status == 'STOP' else ''
            check(results, status, 'pedestal',
                  f'{cause}{gid} 全圖實測中位數 {measured:g} ADU{normalized}，預期 {bottom:g} ADU'
                  f'（{data["pedestal_source"]}），相差 {delta:g} ADU（門檻 {tolerance} ADU）。',
                  groups=[gid], delta_adu=delta)

    if kind == 'dark':
        reference = []
        for other in groups:
            if other is group or other['kind'] not in {'bias', 'dark'}:
                continue
            if not same_settings(group, other, exposure=other['kind'] == 'dark'):
                continue
            sample = other['measurement']
            value = sample.get('median_adu')
            if value is not None and sample['saturated_px'] == 0 and (
                bottom is None or abs(value - bottom) <= limits.PEDESTAL_TOL_ADU
            ):
                reference.append(value)
        baseline = median(reference) if reference else bottom
        source = '同設定的 bias／dark 實測' if reference else data['pedestal_source']
        data['dark_reference_adu'], data['dark_reference_source'] = baseline, source
        saturated = data['saturated_px']
        if baseline is None or saturated is None:
            check(results, 'WARN', 'dark_type_unverified',
                  f'請確認拍攝類型、底值與相機白位。{gid} 無法檢查疑似誤標成暗場的光場。', groups=[gid])
        else:
            excess = measured - baseline
            status = 'STOP' if excess > limits.LIGHT_VS_DARK_ADU and saturated > 0 else 'OK'
            cause = '這組是不是被標成 Dark 的 light？' if status == 'STOP' else ''
            check(results, status, 'dark_type',
                  f'{cause}{gid} 中位數 {measured:g} ADU{normalized}，相對底值 {baseline:g} ADU（{source}）'
                  f'高出 {excess:g} ADU，抽樣有 {saturated} 個飽和像素（差值門檻 {limits.LIGHT_VS_DARK_ADU} ADU）。',
                  groups=[gid], excess_adu=excess, saturated_px=saturated)

    if kind == 'flat':
        white = data.get('white_adu', camera.get('white'))
        if bottom is None or white is None or white <= bottom:
            check(results, 'WARN', 'flat_unverified',
                  f'請確認 OFFSET 標頭與相機白位設定。{gid} 缺有效白位或底值，無法比對平場亮度。', groups=[gid])
            return
        center = data['center_median_adu']
        frac = (center - bottom) / (white - bottom)
        data['flat_fraction'] = frac
        sample_levels = [(sample['center_median_adu'] - bottom) / (white - bottom) for sample in data['samples']]
        low, high = min(sample_levels), max(sample_levels)
        data['flat_fraction_range'] = [low, high]
        if high > limits.FLAT_STOP_HIGH_FRAC:
            status = 'STOP'
        elif low < limits.FLAT_WARN_LOW_FRAC or high > limits.FLAT_WARN_HIGH_FRAC:
            status = 'WARN'
        else:
            status = 'OK'
        cause = '平場是否曝光過長或光源太亮？' if high > limits.FLAT_WARN_HIGH_FRAC else '平場是否曝光太短或光源太暗？'
        normalized = ('' if data['center_median_normalized'] is None else
                      f'（Siril 正規化 {data["center_median_normalized"]:.6f}）')
        check(results, status, 'flat_level',
              f'{cause if status != "OK" else ""}{gid} 中央中位數 {center:g} ADU{normalized}，減底值 {bottom:g} ADU'
              f'（{data["pedestal_source"]}）後，占可用範圍 {frac:.1%}，各抽樣幀為 {low:.1%}–{high:.1%}，白位 {white:g} ADU'
                  f'（超出 {limits.FLAT_WARN_LOW_FRAC:.0%}–{limits.FLAT_WARN_HIGH_FRAC:.0%} 即警告，'
              f'高於 {limits.FLAT_STOP_HIGH_FRAC:.0%} 停止）。',
              groups=[gid], fraction=frac, fraction_range=[low, high])
