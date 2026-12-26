"""從同批影像與暗場資料庫選擇校正檔。"""

from collections import defaultdict
import csv
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from pathlib import Path
import re

from .rigs import CAMERAS

from . import config, limits
from .checks import check, pedestal, temperature
from .headers import number

LOCAL_KINDS = {'dark', 'bias', 'flatdark', 'flat'}


def setpoint(group):
    recorded = {frame['meta']['set_temp_c'] for frame in group['frames'] if frame['meta']['set_temp_c'] is not None}
    if len(recorded) == 1:
        return next(iter(recorded)), 'FITS SET-TEMP'
    if not recorded and (measured := temperature(group)) is not None:
        return int(Decimal(str(measured)).quantize(Decimal('1'), rounding=ROUND_HALF_UP)), '由 CCD-TEMP 推估'
    return None, None


def within_temperature(first, second):
    return first is not None and second is not None and abs(first - second) <= limits.TEMP_MATCH_C


def matching_capture(group, other, *, exposure=False, offset=True):
    if group['camera'] is None or group['camera'] != other['camera']:
        return False
    cooled = CAMERAS[group['camera']]['cooled']
    settings, reference = group['settings'], other['settings']
    if cooled:
        keys = ('gain', 'xbinning', 'offset') if offset else ('gain', 'xbinning')
    else:
        keys = ('iso',)
    if any(settings[key] is None or settings[key] != reference[key] for key in keys):
        return False
    if any(settings[key] != reference[key] for key in ('width', 'height')):
        return False
    if not exposure:
        return True
    if not limits.exposure_ranges_match(group['exposure_range_s'], other['exposure_range_s']):
        return False
    if not cooled:
        return True
    if not within_temperature(group['temp_set_c'], other['temp_set_c']):
        return False
    measured, other_measured = temperature(group), temperature(other)
    return measured is None or other_measured is None or within_temperature(measured, other_measured)


def pick_local(group, candidates):
    def rank(other):
        return (other['night'] != group['night'], other['rig'] != group['rig'], -other['count'], other['id'])

    return min(candidates, key=rank, default=None)


def local_ref(group):
    return dict(id=f'master_{group["id"]}', source='batch', group=group['id'], kind=group['kind'])


def library_entries():
    path = config.DARKLIB / 'index.csv'
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        keys = ('exposure_s', 'gain', 'offset', 'bin', 'temp_setpoint_c')
        if not {'file', 'type', 'camera', *keys}.issubset(reader.fieldnames or ()):
            raise ValueError('索引缺少檔名、類型、相機或拍攝設定欄位')
        entries = []
        for row in reader:
            kind = (row['type'] or '').strip().casefold()
            kind = kind.replace('-', '')
            if kind not in {'dark', 'bias', 'flatdark'}:
                continue
            file = (config.DARKLIB / row['file']).resolve()
            exposure, gain, offset, binning, temp = (number(row[key]) for key in keys)
            root = config.DARKLIB.resolve()
            if (not row['file'] or not file.is_relative_to(root) or None in (gain, offset, binning, temp)
                    or (kind != 'bias' and exposure is None)):
                raise ValueError(f'第 {reader.line_num} 列的路徑或拍攝設定無效')
            if file.is_file():
                entries.append(dict(kind=kind, path=file, camera=(row['camera'] or '').strip().casefold(),
                                    exposure_s=exposure, gain=gain, offset=offset, xbinning=binning, temp_set_c=temp))
    return entries


def library_ref(entry):
    path = entry['path']
    relative = path.relative_to(config.DARKLIB.resolve()).with_suffix('')
    return dict(id=f'master_library_{str(relative).replace("/", "_")}', source='library', kind=entry['kind'],
                path=str(path), temp_set_c=entry['temp_set_c'])


def library_candidates(group, kind, entries, *, offset=True, allow_bias_temperature=False):
    settings = group['settings']
    if group['temp_set_c'] is None or any(settings[key] is None for key in ('gain', 'offset', 'xbinning')):
        return []
    camera = group['camera']
    aliases = {name.casefold() for name in (camera, *CAMERAS[camera].get('instrume', ()))}
    return [entry for entry in entries if entry['kind'] == kind and entry['camera'] in aliases
            and all(entry[key] == settings[key] for key in ('gain', 'xbinning'))
            and (entry['offset'] == settings['offset']) == offset
            and (within_temperature(group['temp_set_c'], entry['temp_set_c'])
                 or kind == 'bias' and allow_bias_temperature)
            and (kind == 'bias' or limits.exposure_ranges_match(group['exposure_range_s'], [entry['exposure_s']]))]


def pick_library(group, kind, entries, **kwargs):
    candidates = library_candidates(group, kind, entries, **kwargs)
    if not candidates:
        return None, []
    chosen = min(candidates, key=lambda entry: (
        abs(entry['temp_set_c'] - group['temp_set_c']),
        abs(entry['exposure_s'] - group['settings']['exposure_s']) if kind != 'bias' else 0,
        str(entry['path']),
    ))
    match = dict(library_ref(chosen), offset=chosen['offset'])
    return match, sorted({str(entry['path']) for entry in candidates})


def measured_delta(source, group, kind, base_offset, reference):
    notes = [(source if source.is_dir() else source.parent) / 'NOTES.md']
    if group['night']:
        # 先看各目標的夜間資料夾，再看改版前以日期命名的專案。
        notes.extend(sorted(config.ROOT.glob(f'*/Raw/{group["night"]}_*/NOTES.md')))
        notes.append(config.ROOT / f'20{group["night"]}' / 'NOTES.md')
    if kind == 'flat':
        label = Path(reference.get('path', '')).stem
        match = re.search(r'BIAS_G\d+_O\d+', label)
        if not match and reference['kind'] == 'bias':
            match = re.match(rf'BIAS_G\d+_O{base_offset}', f'BIAS_G{group["settings"]["gain"]}_O{base_offset}')
        pattern = rf'^- flat-dark = .*?{match[0]}[^\n]*? \+ (\d+) ADU\b' if match else None
    else:
        pattern = rf'^- dark = offset-{base_offset} master dark \+ (\d+) ADU\b'
    if pattern:
        for note in notes:
            try:
                history = re.search(pattern, note.read_text(encoding='utf-8'), flags=re.MULTILINE)
            except (OSError, UnicodeError):
                continue
            if history:
                return dict(path=str(note), add_adu=int(history[1]))
    return None


def synthesis_option(group, local, entries, source, *, flat=False):
    camera = CAMERAS[group['camera']]
    requested = group['settings']['offset']
    if requested is None:
        return None
    roles = ('flatdark', 'bias') if flat else ('dark',)
    for role in roles:
        alternatives = [item for item in local[role] if item['settings']['offset'] not in (None, requested)
                        and matching_capture(group, item, exposure=role != 'bias', offset=False)]
        base = pick_local(group, alternatives)
        if base:
            reference = dict(local_ref(base), offset=base['settings']['offset'], temp_set_c=base['temp_set_c'])
            label = base['id']
        else:
            short = bool(group['exposure_range_s'] and
                         group['exposure_range_s'][-1] < limits.FLAT_NO_DARK_MAX_EXPOSURE_S)
            reference, _ = pick_library(group, role, entries, offset=False, allow_bias_temperature=flat and short)
            if not reference:
                continue
            label = Path(reference['path']).stem
        base_offset = reference['offset']
        top, top_source = pedestal(camera, requested)
        bottom, bottom_source = pedestal(camera, base_offset)
        delta = top - bottom
        provenance = ('（依 rigs.py 的換算表）' if '估計值' not in top_source + bottom_source else
                      '（依 rigs.py 的底值換算，含估計值）')
        description = (f'用 OFFSET {base_offset} 的 `{label}` 合成，'
                       f'加入底值差 {top:g} − {bottom:g} = {delta:g} ADU{provenance}')
        historical = measured_delta(source, group, 'flat' if flat else 'dark', base_offset, reference)
        if historical:
            note = Path(historical['path'])
            description += f'，{note.parent.name}/NOTES.md 記錄實測採用 {historical["add_adu"]} ADU'
        if role == 'bias' and not within_temperature(reference['temp_set_c'], group['temp_set_c']):
            description += f'，偏壓與平場冷卻設定分別為 {reference["temp_set_c"]} °C、{group["temp_set_c"]} °C'
        return dict(action='synthesize', description=description, base=reference['id'], reference=reference,
                    add_adu=delta, historical=historical)
    return None


def plan_calibration(groups, source, results, questions):
    problems = defaultdict(set)
    for result in results:
        if result['status'] == 'STOP' or result['code'] == 'kind_conflict':
            for gid in result['groups']:
                problems[gid].add(result['code'])
    local = defaultdict(list)
    for group in groups:
        camera = CAMERAS.get(group['camera'], {})
        value, origin = setpoint(group) if camera.get('cooled') else (None, None)
        group.update(temp_set_c=value, temp_set_source=origin, calibration={})
        if group['kind'] in LOCAL_KINDS and not problems[group['id']]:
            local[group['kind']].append(group)
        if camera.get('cooled') and value is None:
            questions.add('setpoint', 'SET-TEMP 缺少一致數值，無法用 CCD-TEMP 安全推估。',
                          '冷卻設定值是多少 °C？', ['SETS.temp_set_c'], [group['id']])

    library_users = []
    library_errors = []

    @lru_cache(maxsize=1)
    def read_index():
        try:
            return library_entries()
        except (OSError, TypeError, ValueError, csv.Error) as exc:
            library_errors.append(str(exc))
            return []

    def select_library(group, kind):
        if (not CAMERAS.get(group['camera'], {}).get('cooled') or group['temp_set_c'] is None
                or any(group['settings'][key] is None for key in ('gain', 'offset', 'xbinning'))):
            return None
        library_users.append(group['id'])
        match, candidates = pick_library(group, kind, read_index())
        state = 'unreadable' if library_errors else 'matched' if match else 'unmatched'
        group['dark_library'] = dict(status=state, kind=kind, index=str(config.DARKLIB / 'index.csv'),
                                     candidates=candidates)
        return match

    for group in groups:
        gid, kind = group['id'], group['kind']
        if kind not in {'light', 'flat'} or 'kind_conflict' in problems[gid]:
            continue
        choices = group['calibration']
        if kind == 'flat':
            calibration_set = next((candidate for role in ('flatdark', 'bias')
                                    if (candidate := pick_local(group, [item for item in local[role]
                                         if matching_capture(group, item, exposure=role == 'flatdark')])) is not None), None)
            pin = (local_ref(calibration_set) if calibration_set else
                   select_library(group, 'flatdark') or select_library(group, 'bias'))
            choices['calibrate_with'] = pin
            if pin:
                check(results, 'OK', 'flat_bias_match', f'{gid} 平場校正使用 {pin["id"]}。', groups=[gid])
            else:
                options = []
                if CAMERAS.get(group['camera'], {}).get('cooled'):
                    if option := synthesis_option(group, local, read_index(), source, flat=True):
                        options.append(option)
                options.append(dict(action='capture', description='補拍相符的平場暗場或偏壓場'))
                span = group['exposure_range_s']
                short = span and span[-1] < limits.FLAT_NO_DARK_MAX_EXPOSURE_S
                note = ('本組符合此曝光條件' if short else '本組未確認符合此曝光條件')
                options.append(dict(action='omit', description='平場省略扣除底值，只建議曝光'
                                    f'低於 {limits.FLAT_NO_DARK_MAX_EXPOSURE_S:g} 秒（{note}）'))
                questions.add('flat_bias', '同批與暗場資料庫缺相符的平場暗場或偏壓主檔。',
                              '這組平場要怎麼扣除底值？', ['MASTERS.calibrate_with'], [gid], options=options)
            continue

        # 晚待填（相機時鐘不準）時，只認依相機相對時間歸給這組光場的平場（ingest.attach_by_camera_clock），
        # 不認同樣待填、但相隔超過 SESSION_GAP_H 的平場：那可能是別晚拍的。
        flats = [item for item in groups if item['kind'] == 'flat'
                 and group['rig'] is not None and (item['night'], item['rig']) == (group['night'], group['rig'])
                 and (group['night'] is not None or gid in item.get('clock_lights', ()))
                 and 'kind_conflict' not in problems[item['id']]]
        choices['flat'] = local_ref(flats[0]) if len(flats) == 1 else None
        if len(flats) == 1:
            note = '。請先處理光場的 binning STOP' if 'binning_mismatch' in problems[gid] else ''
            check(results, 'OK', 'flat_match', f'{gid} 草稿接到同晚唯一平場 {flats[0]["id"]}{note}。',
                  groups=[gid, flats[0]['id']])
        elif len(flats) > 1:
            candidates = '、'.join(f'`{item["id"]}`（{"、".join(Path(folder).name for folder in item["folders"])}）'
                                  for item in flats)
            questions.add('flat', f'同晚同器材有多組平場：{candidates}。',
                          '這些光場要配哪組平場？', ['LIGHTSETS.flat'], [gid])
        else:
            questions.add('flat', '這個拍攝晚與器材缺少可配對的平場。',
                          '相機有沒有拆下來過？可以借用哪一晚的平場？',
                          ['LIGHTSETS.flat', 'MASTERS.borrowed_from', 'MASTERS.reason'], [gid])

        if 'binning_mismatch' in problems[gid]:
            choices['dark'] = None
            continue
        matched = pick_local(group, [item for item in local['dark'] if matching_capture(group, item, exposure=True)])
        dark = local_ref(matched) if matched else select_library(group, 'dark')
        choices['dark'] = dark
        if dark:
            check(results, 'OK', 'dark_match', f'{gid} 使用{"同批" if matched else "暗場資料庫"}的 {dark["id"]}。',
                  groups=[gid, matched['id']] if matched else [gid], match=dark)
        else:
            if CAMERAS.get(group['camera'], {}).get('cooled'):
                option = synthesis_option(group, local, read_index(), source)
                options = ([option] if option else []) + [
                    dict(action='exclude', description='排除這些光場'),
                    dict(action='capture', description='補拍相符暗場'),
                ]
            else:
                options = [
                dict(action='capture', description='補拍同相機、曝光與 ISO 的暗場'),
                dict(action='specify', description='指定可驗證設定相符的主暗場'),
                dict(action='exclude', description='排除這些光場'),
                ]
            reason = '同批與暗場資料庫缺相符的暗場。' if CAMERAS.get(group['camera'], {}).get('cooled') else '同批缺相符的暗場。'
            questions.add('dark', reason, '這些光場要怎麼處理？', ['LIGHTSETS.dark', 'MASTERS'],
                          [gid], options=options)
    if library_errors:
        check(results, 'WARN', 'dark_library_read',
              f'請確認暗場資料庫路徑與索引欄位。{config.DARKLIB / "index.csv"} 讀取失敗（{library_errors[0]}）。',
              groups=sorted(set(library_users)))
    for question in questions.items.values():
        if question['code'] in {'dark', 'flat_bias'}:
            check(results, 'WARN', f'{question["code"]}_missing',
                  f'請核對拍攝設定或補拍。{question["reason"]} 選項見 {question["id"]}。',
                  groups=question['groups'])
