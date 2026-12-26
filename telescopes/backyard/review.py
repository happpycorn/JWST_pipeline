"""在使用者填答後，重新比對草稿、原始標頭與像素抽樣。"""

from collections import Counter
from datetime import datetime
from pathlib import Path
import re

from .rigs import RIGS

from . import limits, report
from .checks import check, header_checks, measure_groups
from .headers import read_meta
from .manifest import placeholders

PIXEL_CODES = {'pixel_read', 'binning_match', 'binning_mismatch', 'binning_unverified', 'pedestal',
               'pedestal_unverified', 'dark_type', 'dark_type_unverified', 'flat_level', 'flat_unverified'}
HEADER_CODES = {'settings_changed', 'folder_settings', 'exposure_group', 'mixed_light_settings',
                'temperature_match', 'temperature_unmeasured'}
DECLARATIONS = {'exposure_s': ('exposure_s', '秒'), 'gain': ('gain', '相機刻度'),
                'iso': ('iso', '感光度'), 'offset': ('offset', '相機刻度'),
                'binning': ('xbinning', '倍'), 'width_px': ('width', 'px'), 'height_px': ('height', 'px')}


def valid_night(value):
    if not isinstance(value, str) or not re.fullmatch(r'\d{6}', value):
        return False
    try:
        datetime.strptime(value, '%y%m%d')
    except ValueError:
        return False
    return True


def component(value):
    return isinstance(value, str) and value not in {'', '.', '..'} and not any(c in value for c in '/\\\0\r\n')


def set_filenames(settings, group):
    rename = settings.get('rename', {})
    if rename == report.FILL:
        rename = {}
    if not isinstance(rename, dict):
        raise ValueError(f'{group["id"]} 的 rename 須為原路徑對應新檔名的字典。')
    paths = {frame['path'] for frame in group['frames']}
    if rename.keys() - paths:
        raise ValueError(f'{group["id"]} 的 rename 含未盤點的原路徑。')
    names = {path: rename.get(path, Path(path).name) for path in paths}
    if any(not component(name) for name in names.values()):
        raise ValueError(f'{group["id"]} 的檔名有路徑分隔符號或無效字元。')
    return names


def valid_set_dir(kind, value):
    if not isinstance(value, str):
        return False
    if kind in report.DESTINATIONS:
        return value.rstrip('/') == report.DESTINATIONS[kind].rstrip('/')
    parts = value.rstrip('/').split('/')
    return kind == 'light' and len(parts) == 2 and parts[0] == 'Lights' and component(parts[1])


def inspect_set(draft, group, settings, results):
    gid = group['id']
    names = set_filenames(settings, group)
    declared = settings.get('files')
    if (not isinstance(declared, list) or any(not component(name) for name in declared) or
            Counter(declared) != Counter(names.values()) or
            len(set(names.values())) != len(names) or settings.get('count') != len(declared)):
        check(results, 'STOP', 'set_count', f'{gid} 的檔名或張數與盤點不同，請核對 files、count 和 rename。', groups=[gid])
        return None
    exclude = settings.get('exclude', {})
    if exclude == report.FILL:
        exclude = {}
    if (not isinstance(exclude, dict) or exclude.keys() - set(declared) or
            any(not isinstance(reason, str) or not reason.strip() for reason in exclude.values())):
        raise ValueError(f'{gid} 的 exclude 須為已盤點檔名對應排除原因的字典。')
    if (len(exclude) < len(declared) and settings.get('dir') != report.FILL
            and not valid_set_dir(settings.get('kind'), settings.get('dir'))):
        check(results, 'STOP', 'set_directory', f'{gid} 的類型與搬檔資料夾不一致，請核對 SETS.kind 和 SETS.dir。', groups=[gid])
    if settings.get('night') not in (report.FILL, draft.data.get('NIGHT')):
        check(results, 'STOP', 'set_night', f'{gid} 的歸屬晚和草稿 NIGHT 不一致，請用台灣當地 YYMMDD。', groups=[gid])
    frames = []
    for frame in group['frames']:
        path = Path(frame['path'])
        if names[str(path)] in exclude:
            continue
        try:
            stat = path.stat()
            if 'source_bytes' in frame and (stat.st_size, stat.st_mtime_ns) != (frame['source_bytes'], frame['source_mtime_ns']):
                raise ValueError('原始檔自盤點後已有變動，請重新盤點')
            meta = read_meta(path)
        except (OSError, TypeError, ValueError, OverflowError) as exc:
            check(results, 'STOP', 'source_read', f'{gid} 無法重新讀取原始檔 {path}（{exc}）。', groups=[gid], path=str(path))
            continue
        frames.append(dict(frame, meta=meta))
    if not frames:
        return None
    observed = dict(group['settings'])
    observed.update({field: frames[0]['meta'][field] for field in observed
                     if group['format'] == 'fits' or field not in {'xbinning', 'width', 'height'}})
    for declared_key, (key, unit) in DECLARATIONS.items():
        expected = settings.get(declared_key)
        if expected in (None, report.FILL):
            continue
        if group['format'] == 'raw' and key in {'xbinning', 'width', 'height'}:
            values = {observed[key]}
        else:
            values = {frame['meta'][key] for frame in frames}
        values.discard(None)
        if key == 'exposure_s':
            mismatch = any(type(expected) not in {int, float} or not limits.exposure_matches(expected, value)
                           for value in values)
        else:
            mismatch = any(expected != value for value in values)
        if mismatch:
            prompt = '曝光單位是否把毫秒當成秒？' if key == 'exposure_s' else '是不是選錯拍攝設定或換了單位？'
            check(results, 'STOP', f'declared_{declared_key}', f'{prompt}{gid} 宣告 {declared_key} 為 {expected} {unit}，'
                  f'實測或標頭為 {"、".join(map(str, sorted(values)))} {unit}。', groups=[gid])
    exposures = [frame['meta']['exposure_s'] for frame in frames if frame['meta']['exposure_s'] is not None]
    return dict(group, frames=frames, settings=observed, kind=settings['kind'] if settings['kind'] != report.FILL else group['kind'],
                camera=settings['camera'] if settings['camera'] != report.FILL else group['camera'],
                night=settings['night'] if settings['night'] != report.FILL else group['night'], count=len(frames),
                exposure_range_s=[min(exposures), max(exposures)] if exposures else None)


def inspect_references(draft, available, active, results, *, formal=False):
    data = draft.data
    masters = data['MASTERS']

    def reference(gid, value, name, *, allow_none=False):
        if value == report.FILL or (allow_none and value is None):
            return
        if not isinstance(value, str) or value not in masters:
            check(results, 'STOP', 'master_reference', f'{gid} 的 {name} 找不到主檔 {value}，請核對 MASTERS 編號。', groups=[gid])

    for gid, light in data['LIGHTSETS'].items():
        frames = light['frames']
        if frames not in data['SETS']:
            check(results, 'STOP', 'lightset_source', f'{gid} 找不到 SETS 的來源組 {frames}。', groups=[gid])
        if frames in active:
            for field in ('dark', 'flat'):
                reference(frames, light.get(field), field)
    for mid, master in masters.items():
        gid = master.get('frames') or mid
        if master.get('frames') and not master.get('source_manifest') and gid not in data['SETS']:
            check(results, 'STOP', 'master_source', f'{mid} 找不到 SETS 的來源組 {gid}。', groups=[gid])
        if master.get('source_manifest') and master['source_manifest'] not in available:
            check(results, 'STOP', 'master_source', f'{mid} 的跨草稿來源不存在，請核對原始盤點資料夾。', groups=[gid])
        if master.get('path') and not (formal and master.get('borrowed_from')) and not Path(master['path']).is_file():
            check(results, 'STOP', 'master_source', f'{mid} 的檔案不存在，請核對暗場資料庫：{master["path"]}。', groups=[gid])
        if 'synth' in master:
            synth = master['synth']
            if (not isinstance(synth, dict) or type(synth.get('add_adu')) is not int or
                    not isinstance(synth.get('reason'), str) or not synth['reason'].strip() or synth.get('base') == mid):
                check(results, 'STOP', 'synth_format', f'{mid} 的 synth 須有其他主檔編號、整數 ADU 與合成原因。', groups=[gid])
            else:
                reference(gid, synth.get('base'), 'synth.base')
        if master.get('kind') == 'flat' and gid in active:
            reference(gid, master.get('calibrate_with'), 'calibrate_with', allow_none=True)


def review(plan, drafts, *, extra_references=(), formal=False):
    baseline = plan.get('ingest_checks', plan['checks'])
    results, active, known = [], [], set()
    groups = {group['id']: group for group in plan['groups']}
    owners = {}
    for draft in drafts:
        data = draft.data
        for field in placeholders(data):
            check(results, 'STOP', 'placeholder', f'{draft.path.name} 的 {field} 還有 {report.FILL}。', path=field)
        if data.get('NIGHT') != report.FILL and not valid_night(data.get('NIGHT')):
            check(results, 'STOP', 'manifest_night', f'{draft.path.name} 請以台灣當地 YYMMDD 填寫有效拍攝晚。')
        if data.get('RIG') != report.FILL and data.get('RIG') not in RIGS:
            check(results, 'STOP', 'manifest_rig', f'{draft.path.name} 的 RIG 未登記，請核對器材名稱。')
        if not isinstance(data.get('SITE'), str) or not data['SITE'].strip():
            check(results, 'STOP', 'manifest_site', f'{draft.path.name} 請填入拍攝地點 SITE。')
        for gid, settings in data['SETS'].items():
            if gid in known or gid not in groups:
                raise ValueError(f'{gid} 在草稿中重複或未出現在盤點，請核對 SETS。')
            known.add(gid)
            owners[gid] = draft
            if candidate := inspect_set(draft, groups[gid], settings, results):
                active.append(candidate)
    active_ids = {group['id'] for group in active}
    header_checks(results, [frame for group in active for frame in group['frames']], active)
    measure_groups(results, active)
    failed_raw = {gid for item in baseline if item['code'] == 'raw_convert' for gid in item['groups']}
    for group in active:
        gid = group['id']
        if group['format'] == 'raw' and gid not in failed_raw and not group['measurement'].get('samples'):
            check(results, 'STOP', 'raw_convert', f'{gid} 缺少已匯入的 CFA FITS 抽樣，請重跑 pipe ingest。', groups=[gid])
    for item in baseline:
        ids = item['groups']
        if item['code'] in PIXEL_CODES | HEADER_CODES or (ids and not active_ids.intersection(ids) and item['code'] != 'header_read'):
            continue
        if item['code'] in {'flat_bias_missing', 'dark_missing'} and all(
                (owners[gid].data['MASTERS'].get(f'master_{gid}', {}).get('calibrate_with', report.FILL)
                 if item['code'] == 'flat_bias_missing' else
                 owners[gid].data['LIGHTSETS'].get(gid, {}).get('dark', report.FILL)) != report.FILL
                for gid in ids if gid in active_ids):
            continue
        result = item.copy()
        result.setdefault('id', '.'.join([item['code'], *sorted(ids)]))
        results.append(result)
    available = {draft.path.name for draft in drafts} | set(extra_references)
    for draft in drafts:
        inspect_references(draft, available, active_ids, results, formal=formal)
    accepts = []
    for draft in drafts:
        mapping = draft.data.get('accept', {})
        if not isinstance(mapping, dict) or any(not isinstance(value, str) or not value.strip() for value in mapping.values()):
            raise ValueError(f'{draft.path.name} 的 accept 須為檢查編號對應放行原因。')
        accepts.append((draft, mapping))
    stops_by_code = Counter(item['code'] for item in results if item['status'] == 'STOP')
    for item in results:
        if item['status'] == 'STOP' and item['code'] != 'placeholder':
            for draft, mapping in accepts:
                if item['groups'] and not any(owners.get(gid) is draft for gid in item['groups']):
                    continue
                reason = mapping.get(item['id'])
                if reason is None and stops_by_code[item['code']] == 1:
                    reason = mapping.get(item['code'])
                if reason:
                    item.update(status='已放行', accepted_reason=reason)
                    break
    return results
