"""唯讀掃描原始影像、辨識拍攝組別並產生盤點草稿。"""

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from math import atan2, cos, degrees, radians, sin
import os
from pathlib import Path
import re
from statistics import median

from .rigs import CAMERAS, FILTERS, OPTICS, RIGS

from . import astrometry, calibration, config, limits, measure, report, siril
from .checks import check, format_ranges, header_checks, measure_groups, ranges
from .fitsio import read_header
from .headers import FITS_EXTENSIONS, RAW_EXTENSIONS, number, read_meta
from .targets import load_targets, match_target

TAIWAN = timezone(timedelta(hours=limits.TAIWAN_UTC_OFFSET_H))
KINDS = {'light': '光場', 'dark': '暗場', 'flat': '平場', 'flatdark': '平場暗場', 'bias': '偏壓場'}
CALIBRATION_KINDS = {'dark', 'flat', 'flatdark', 'bias'}
SETTINGS = ('exposure_s', 'gain', 'iso', 'offset', 'xbinning', 'width', 'height')
ARCHIVE_SUFFIXES = {'.zip', '.7z', '.rar', '.gz', '.bz2', '.xz', '.tar', '.tgz', '.tbz', '.txz', '.fz'}
KIND_PATTERN = re.compile(r'flat[ _-]*darks?|twilight[ _-]*flats?|lights?|darks?|flats?|bias(?:es)?|offsets?',
                          re.IGNORECASE)


def guess_kind(text):
    # 平場暗場須先於平場與暗場判定，分隔符號可包含底線、連字號或空白。
    for match in KIND_PATTERN.finditer(text):
        value = re.sub(r'[ _-]', '', match[0].lower())
        if value.startswith(('bias', 'offset')):
            return 'bias'
        if value.startswith('twilightflat'):
            return 'flat'
        kind = value.rstrip('s')
        if kind in KINDS:
            return kind
    return None


def named_kind(path, root):
    for component in reversed(path.relative_to(root).parts):
        if kind := guess_kind(component):
            return kind
    return guess_kind(root.name)


def header_kind(value):
    if not value:
        return None
    kind = re.sub(r'[ _-]', '', value.lower()).removesuffix('frame')
    return 'bias' if kind == 'offset' else kind if kind in KINDS else None


def identify_camera(meta, extension):
    for name, camera in CAMERAS.items():
        if extension in FITS_EXTENSIONS:
            options = camera.get('instrume', ())
            if meta['instrume'] and meta['instrume'].casefold() in {value.casefold() for value in options}:
                return name
        elif (extension in camera.get('extensions', ()) and meta['model'] and
              meta['model'].casefold() == camera['model'].casefold() and
              ('serial' not in camera or camera['serial'] == meta['serial'])):
            return name
    return None


def identify_rig(camera, focal_mm):
    candidates = [name for name, rig in RIGS.items() if camera == rig['camera']]
    if len(candidates) == 1:
        return candidates[0], candidates
    if focal_mm is not None:
        candidates = [name for name in candidates if (
            abs(focal_mm - OPTICS[RIGS[name]['optics']]['focallen_mm']) <=
            OPTICS[RIGS[name]['optics']]['focallen_mm'] * limits.FOCAL_MATCH_FRAC
        )]
    return (candidates[0] if len(candidates) == 1 else None), candidates


def observing_night(local_time):
    return (local_time - timedelta(hours=limits.NIGHT_BOUNDARY_H)).strftime('%y%m%d')


def time_info(meta, now):
    if meta['date_obs_utc']:
        utc = datetime.fromisoformat(meta['date_obs_utc'])
        local = utc.astimezone(TAIWAN)
    elif meta['local_time']:
        local = datetime.fromisoformat(meta['local_time']).replace(tzinfo=TAIWAN)
        utc = local.astimezone(timezone.utc)
    else:
        reason = '拍攝時間標頭格式有誤' if meta.get('time_label') is not None else '標頭缺拍攝時間'
        return None, None, None, reason
    if local.year < limits.MIN_CAPTURE_YEAR:
        return utc, local, None, f'早於 {limits.MIN_CAPTURE_YEAR} 年'
    if utc > now:
        return utc, local, None, '晚於盤點時間'
    return utc, local, observing_night(local), None


def files_under(source):
    if source.is_file():
        if source.suffix.lower() in ARCHIVE_SUFFIXES:
            raise ValueError(f'請先解壓縮再盤點：{source}')
        return [source]
    if not source.is_dir():
        raise ValueError(f'請確認檔案或資料夾路徑：{source}')
    output_root = (config.WORK / 'ingest').resolve()

    def walk_error(error):
        raise error

    paths = []
    for current, folders, names in os.walk(source, onerror=walk_error):
        folder = Path(current)
        folders[:] = sorted(name for name in folders if folder / name != output_root)
        paths.extend(folder / name for name in sorted(names) if (folder / name).is_file())
    return paths


@lru_cache(maxsize=512)
def project_folder(folder):
    if folder.name.casefold() in config.RESERVED_DIRS:
        return False
    legacy = (all((folder / part).is_dir() for part in ('Scripts', 'Masters', 'Stacks', 'Work')) and
              any((folder / 'Scripts').glob('*.ssf')))
    per_target = all((folder / part).is_dir() for part in ('Raw', 'Masters', 'Stacks'))
    return legacy or per_target


def derived_reason(path, root, header):
    if (number(header.get('STACKCNT')) or 0) > 0 or str(header.get('IMAGETYP', '')).lower().startswith('master'):
        return 'FITS 標頭含疊合張數或主檔類型'
    # StellaVita 標頭會被中間檔沿用，僅在有 Siril 腳本及既有產物結構的專案使用此判斷。
    for parent in path.parents:
        if parent.name in {'Masters', 'Stacks', 'Work'} and project_folder(parent.parent):
            return f'Siril 專案的 {parent.name}/ 產出'
        if parent == root.parent:
            break
    return None


def scan(source, now, targets, catalog, results):
    frames, non_astronomy, derived, unreadable = [], [], [], []
    root = source if source.is_dir() else source.parent

    @lru_cache(maxsize=8192)
    def target_at(ra, dec):
        return match_target(ra, dec, targets, catalog)

    for path in files_under(source):
        extension = path.suffix.lower()
        if extension not in FITS_EXTENSIONS | RAW_EXTENSIONS:
            non_astronomy.append(str(path))
            continue
        is_fits = extension in FITS_EXTENSIONS
        try:
            header = None
            if is_fits:
                header, _ = read_header(path)
                if (reason := derived_reason(path, root, header)) is not None:
                    derived.append(dict(path=str(path), reason=reason))
                    continue
                if header.get('SIMPLE') is not True:
                    raise ValueError('缺少有效的 SIMPLE FITS 標頭。')
            meta = read_meta(path, header=header)
        except (OSError, ValueError, TypeError, OverflowError) as exc:
            unreadable.append(str(path))
            check(results, 'STOP', 'header_read',
                  f'請確認副檔名與原檔是否正確、是否已複製完整。{path} 標頭讀取失敗（{exc}）。', path=str(path))
            continue
        camera = identify_camera(meta, extension)
        rig, candidates = identify_rig(camera, meta['focallen_mm'])
        source_stat = path.stat()
        from_name = named_kind(path, root)
        from_header = header_kind(meta['kind_header'])
        kind = from_header or (from_name if meta['kind_header'] is None else None)
        utc, local, night, time_error = time_info(meta, now)
        matched = target_at(meta['ra_deg'], meta['dec_deg']) if kind == 'light' else None
        frames.append(dict(path=str(path), format='fits' if is_fits else 'raw', meta=meta, camera=camera,
                           rig=rig, rig_candidates=candidates, kind=kind, kind_name=from_name,
                           source_bytes=source_stat.st_size, source_mtime_ns=source_stat.st_mtime_ns,
                           kind_header_normalized=from_header, night=night, time_error=time_error,
                           utc=utc.isoformat() if utc else None, local=local.isoformat() if local else None,
                           target=matched['name'] if matched else None))
    return frames, non_astronomy, derived, unreadable


def time_range(frames, field):
    values = [frame[field] for frame in frames if frame[field] is not None]
    times = [datetime.fromisoformat(value) for value in values]
    return [min(times).isoformat(), max(times).isoformat()] if times else None


def pointing_center(frames):
    # 用單位球向量取平均，避免赤經跨越 0° 時算出錯誤的中心。
    pairs = [(radians(m['ra_deg']), radians(m['dec_deg'])) for f in frames
             if (m := f['meta'])['ra_deg'] is not None and m['dec_deg'] is not None]
    if not pairs:
        return None
    x = sum(cos(dec) * cos(ra) for ra, dec in pairs)
    y = sum(cos(dec) * sin(ra) for ra, dec in pairs)
    z = sum(sin(dec) for _, dec in pairs)
    if not (x or y or z):
        return None
    return dict(ra_deg=degrees(atan2(y, x)) % 360, dec_deg=degrees(atan2(z, (x*x + y*y)**0.5)),
                source='FITS RA/DEC 標頭指向（J2000 十進位度）')


def exposure_buckets(frames):
    known = sorted((frame for frame in frames if frame['meta']['exposure_s'] is not None),
                   key=lambda frame: frame['meta']['exposure_s'])
    group = []
    for frame in known:
        if group and not limits.exposure_matches(group[0]['meta']['exposure_s'], frame['meta']['exposure_s']):
            yield group
            group = []
        group.append(frame)
    if group:
        yield group
    missing = [frame for frame in frames if frame['meta']['exposure_s'] is None]
    if missing:
        yield missing


def group_name(first, target, settings, named_bins):
    kind = first['kind']
    folder = Path(first['path']).parent.name
    label = re.sub(r'[^\w-]+', '_', target or folder).strip('_') or '待確認'
    exposure = settings['exposure_s']
    if exposure is None:
        exposure_name = '曝光待填'
    else:
        exposure_name = f'{exposure:.3f}'.rstrip('0').rstrip('.') if exposure >= 0.001 else f'{exposure:g}'
        exposure_name += 's'
    parts = [kind or 'unclassified']
    if kind in {'light', None}:
        parts.append(label)
    parts.append(exposure_name)
    for key, prefix in (('gain', 'G'), ('iso', 'ISO'), ('offset', 'O')):
        if settings[key] is not None and (kind != 'light' or key == 'iso'):
            parts.append(f'{prefix}{settings[key]}')
    if named_bins is not None and named_bins > 1:
        parts.append(f'bin{named_bins}')
    return '_'.join(parts)


def unique_name(base, used):
    name, index = base, 2
    while name in used:
        name = f'{base}_{index}'
        index += 1
    used.add(name)
    return name


def make_groups(frames, targets, catalog):
    buckets = defaultdict(list)
    for frame in frames:
        meta = frame['meta']
        # 待辨識的影像以來源資料夾分開，以免把無法確認相同目標或器材的影像混成一組。
        uncertain = frame['camera'] is None or frame['kind'] is None or (frame['kind'] == 'light' and not frame['target'])
        folder = str(Path(frame['path']).parent) if uncertain or frame['night'] is None else None
        key = (frame['camera'], frame['rig'], tuple(frame['rig_candidates']), frame['kind'], frame['target'],
               frame['night'], frame['format'], folder, frame['utc'] is not None, *(meta[field] for field in SETTINGS[1:]))
        buckets[key].append(frame)
    sessions = []
    for bucket in (cluster for members in buckets.values() for cluster in exposure_buckets(members)):
        ordered = sorted(bucket, key=lambda f: (f['utc'] or '', f['path']))
        session = [ordered[0]]
        for frame in ordered[1:]:
            if frame['utc'] is not None:
                prev = datetime.fromisoformat(session[-1]['utc'])
                current = datetime.fromisoformat(frame['utc'])
                if current - prev > timedelta(hours=limits.SESSION_GAP_H):
                    sessions.append(session)
                    session = []
            session.append(frame)
        sessions.append(session)
    groups, ids = [], set()
    for members in sorted(sessions, key=lambda group: min(f['path'] for f in group)):
        first = members[0]
        location = pointing_center(members) if first['kind'] == 'light' else None
        target_match = match_target(location['ra_deg'], location['dec_deg'], targets, catalog) if location else None
        target = target_match['name'] if target_match else None
        settings = {field: first['meta'][field] for field in SETTINGS}
        camera = CAMERAS.get(first['camera'])
        named_bins = settings['xbinning']
        if first['format'] == 'fits' and camera:
            named_bins = measure.inferred_binning(settings['width'], settings['height'], camera) or named_bins
        gid = unique_name(group_name(first, target, settings, named_bins), ids)
        for frame in members:
            frame['group'] = gid
        group_ranges = ranges(members)
        exposures = [frame['meta']['exposure_s'] for frame in members if frame['meta']['exposure_s'] is not None]
        groups.append(dict(id=gid, kind=first['kind'], camera=first['camera'], rig=first['rig'],
                           rig_candidates=first['rig_candidates'], night=first['night'], capture_night=first['night'],
                           format=first['format'], pointing=location, target_match=target_match, target=target,
                           settings=settings, named_bins=named_bins, frames=members,
                           exposure_range_s=[min(exposures), max(exposures)] if exposures else None,
                           ranges=group_ranges, folders=[item['folder'] for item in group_ranges], count=len(members),
                           utc_range=time_range(members, 'utc'), local_range=time_range(members, 'local')))
    return groups


def assign_calibration_nights(groups, results):
    lights_by_camera = defaultdict(lambda: defaultdict(list))
    for group in groups:
        if group['kind'] == 'light' and group['camera'] and group['night']:
            lights_by_camera[group['camera']][group['night']].append(group)
    for group in groups:
        nights = lights_by_camera.get(group['camera'])
        capture = group['capture_night']
        if group['kind'] not in CALIBRATION_KINDS or not capture or not nights:
            continue

        def distance(night):
            return abs((datetime.strptime(night, '%y%m%d') - datetime.strptime(capture, '%y%m%d')).days)

        def time_distance(night):
            taken = datetime.fromisoformat(group['utc_range'][0])
            return min(abs(datetime.fromisoformat(light['utc_range'][0]) - taken) for light in nights[night])

        chosen = min(nights, key=lambda night: (distance(night), time_distance(night), night))
        if distance(chosen) > limits.CALIBRATION_NIGHT_DAYS:
            continue
        group['night'] = chosen
        rigs = {light['rig'] for light in nights[chosen]}
        # 平場跟光學有關：只有在平場本身認不出器材（單眼沒有 FOCALLEN）時才沿用光場的器材。
        if ((group['kind'] != 'flat' or group['rig'] is None)
                and len(rigs) == 1 and None not in rigs and group['rig'] not in rigs):
            group['capture_rig'] = group['rig']
            group['rig'] = next(iter(rigs))
        if chosen != capture:
            check(results, 'OK', 'calibration_night',
                  f'{group["id"]} 拍攝晚 {capture}，歸給 {chosen}（YYMMDD，台灣 UTC+8）。',
                  groups=[group['id']], capture_night=capture, night=chosen, separation_days=distance(chosen))


def attach_by_camera_clock(groups, results):
    """相機時鐘不準（例如 6D 被重設成 2000 或 2012 年）時，拍攝晚算不出來，校正檔就沒辦法歸到光場那一晚。
    但同一台相機在同一批裡的「相對」時間仍然可信：校正檔和光場的相機時間相隔不超過 SESSION_GAP_H，
    就歸給那組光場（沿用它的晚與器材；晚仍待填時兩者一起問一次）。"""
    lights = [g for g in groups if g['kind'] == 'light' and g['camera'] and g['local_range']]
    for group in groups:
        if group['kind'] not in CALIBRATION_KINDS or group['capture_night'] or not group['local_range']:
            continue
        start, end = (datetime.fromisoformat(value) for value in group['local_range'])

        def gap(light):
            l_start, l_end = (datetime.fromisoformat(value) for value in light['local_range'])
            if end < l_start:
                return l_start - end
            if l_end < start:
                return start - l_end
            return timedelta(0)

        same = [light for light in lights if light['camera'] == group['camera']]
        if not same:
            continue
        nearest = min(same, key=gap)
        if gap(nearest) > timedelta(hours=limits.SESSION_GAP_H):
            continue
        near = [light for light in same if gap(light) <= timedelta(hours=limits.SESSION_GAP_H)]
        rigs = {light['rig'] for light in near}
        group['clock_lights'] = [light['id'] for light in near]
        if len(rigs) == 1 and None not in rigs and group['rig'] is None:
            group['rig'] = next(iter(rigs))
        group['night'] = nearest['night']
        check(results, 'OK', 'calibration_clock',
              f'{group["id"]} 的相機時鐘不準，依相機時間的相對間隔（{gap(nearest).total_seconds() / 60:.0f} 分鐘，'
              f'門檻 {limits.SESSION_GAP_H} 小時）歸給 {nearest["id"]}（器材 {group["rig"] or "待填"}，'
              f'拍攝晚 {group["night"] or "待填"}）。', groups=[group['id']], light=nearest['id'])


def measure_raw_groups(groups, output, results):
    for index, group in enumerate(groups, 1):
        if group['format'] != 'raw':
            continue
        gid = group['id']
        camera = CAMERAS.get(group['camera'], {})
        first = group['frames'][0]['meta']
        black, black_source = raw_level(first.get('black_level'), camera.get('black'))
        white, white_source = raw_level(first.get('white_level'), camera.get('white'))
        group['measurement'] = data = dict(expected_pedestal_adu=black, white_adu=white,
                                           pedestal_source=black_source, white_source=white_source)
        frames = measure.sample_frames(group['frames'])
        folder = output / 'samples' / f'g_{index:03d}'
        try:
            products = siril.convert_samples(frames, folder)
            samples = []
            for frame in frames:
                path = products[frame['path']]
                sample = measure.pixel_stats(path, white, central=True, raw_black_adu=black, raw_cfa=True)
                inferred = measure.raw_kind(sample, black, white, frame['meta']['exposure_s'])
                samples.append(dict(sample, path=frame['path'], fits_path=str(path), inferred_kind=inferred))
            sizes = {(sample['width'], sample['height']) for sample in samples}
            if len(sizes) != 1:
                raise ValueError('同組轉檔的影像尺寸不一致，請查看抽樣 FITS。')
        except (OSError, ValueError) as exc:
            check(results, 'STOP', 'raw_convert', f'{gid} 無法匯入原始檔抽樣的 CFA FITS，請先修正 Siril 轉檔。{exc}',
                  groups=[gid])
            continue
        data.update(measure.summarize(samples))
        width, height = sizes.pop()
        group['settings'].update(width=width, height=height)
        binning = measure.inferred_binning(width, height, camera) if camera else None
        group['settings']['xbinning'] = group['named_bins'] = binning
        kinds = {sample['inferred_kind'] for sample in samples}
        kind = kinds.pop() if len(kinds) == 1 else None
        group['kind'] = kind
        if not kind:
            reason = ('樣本類型不一致，請依抽樣檔名拆組或確認類型' if kinds else
                      '缺有效黑位、白位或曝光，請確認原始 ADU 和秒數')
            check(results, 'WARN', 'raw_kind_unverified', f'{gid} {reason}。', groups=[gid])
            continue
        names = {frame['kind_name'] for frame in group['frames'] if frame['kind_name']}
        named = names.pop() if len(names) == 1 else None
        # 影像分不出 flat-dark、dark、bias（都是蓋著拍的暗幀），資料夾或檔名寫 flatdark/bias 時以關鍵字為準。
        dark_like = {'dark', 'bias', 'flatdark'}
        if named and named != kind and named in dark_like and kind in dark_like:
            group['kind_source'] = f'資料夾／檔名關鍵字（影像看起來是{KINDS[kind]}，同屬暗幀，以關鍵字為準）'
            kind = named
        elif named and named != kind:
            group['kind_source'] = f'資料夾／檔名寫{KINDS[named]}，影像看起來是{KINDS[kind]}（待確認）'
        else:
            group['kind_source'] = '由影像推斷' if not named else '資料夾／檔名關鍵字，影像推斷一致'
        group['kind'] = kind
        for frame in group['frames']:
            frame.update(kind=kind, kind_source=group['kind_source'])
        sat = data['saturated_fraction']
        check(results, 'OK', 'raw_kind', f'{gid} 類型：{KINDS[kind]}（{group["kind_source"]}）。抽 {len(samples)} 張，'
              f'實測 {width}×{height} px，全圖中位數 {data["median_adu"]:g} ADU，'
              f'中央中位數 {data["center_median_adu"]:g} ADU，黑位 {black:g} ADU（{black_source}），'
              f'白位 {white:g} ADU（{white_source}），飽和像素 {sat:.3%}。', groups=[gid])
        if named and named != kind:
            # 真正的衝突（例如資料夾寫平場，影像像光場）：不替使用者選，停下來問。
            check(results, 'STOP', 'raw_kind_conflict', f'請核對資料夾或檔名。{gid} 的資料夾／檔名寫{KINDS[named]}，'
                  f'但影像看起來是{KINDS[kind]}（中央亮度、亮點比例見盤點表）。最常見的原因是檔案放錯資料夾；'
                  f'也可能是平場過曝或光場被雲遮滿。', groups=[gid], kind_name=[named], inferred_kind=kind)


def raw_level(tag, registered):
    # DNG 容許每個 CFA 位置各有一個黑位。全圖統計以位置中位數為基準。
    if isinstance(tag, (list, tuple)):
        values = [value for item in tag if (value := number(item)) is not None]
        if values:
            return median(values), '相機原始標頭各位置中位數'
    elif (value := number(tag)) is not None:
        return value, '相機原始標頭'
    return registered, '器材登記值' if registered is not None else None


class Questions:
    def __init__(self):
        self.items = {}

    def add(self, code, reason, prompt, fields, groups, *, scope=None, options=()):
        key = (code, reason, prompt, tuple(fields), scope, tuple(item['description'] for item in options))
        if key not in self.items:
            self.items[key] = dict(id=f'Q{len(self.items) + 1:03d}', code=code, reason=reason,
                                   prompt=prompt, fields=fields, groups=[])
            if scope is not None:
                self.items[key]['scope'] = scope
            if options:
                self.items[key]['options'] = options
        entry = self.items[key]
        entry['groups'] = sorted(set(entry['groups']) | set(groups))


def group_values(group, field):
    return {frame['meta'][field] for frame in group['frames']}


def group_questions(groups, results, questions):
    for group in groups:
        gid = group['id']
        rig, camera, kind = group['rig'], group['camera'], group['kind']
        if not camera:
            reason = ('INSTRUME 未記錄已登記的相機' if group['format'] == 'fits' else
                      'EXIF 的機型或機身序號缺少，或與器材登記不符')
            questions.add('camera', reason, '使用哪一台相機？', ['SETS.camera', 'RIG'], [gid])
        if not rig:
            candidates = '、'.join(group['rig_candidates'])
            if candidates:
                reason = f'標頭無法唯一辨識光學組合，候選為 {candidates}'
            else:
                reason = '沒有相符的器材組合，請核對相機型號、機身序號及 FOCALLEN（mm）'
            questions.add('rig', reason, '這批用了哪套器材？', ['RIG', 'STACKS.rig'], [gid])
        if kind is None:
            reason = ('抽樣影像尚未匯入，或缺足夠資訊以推斷類型' if group['format'] == 'raw' else
                      'IMAGETYP 與檔名或資料夾無法判定類型')
            questions.add('kind', reason,
                          '這些是光場、暗場、平場、平場暗場，還是偏壓場？', ['SETS.kind', 'SETS.dir'], [gid])
            check(results, 'WARN', 'unknown_kind',
                  f'請確認檔名與資料夾是否標出影像類型。{gid} 無法辨識類型，請確認 IMAGETYP。', groups=[gid])
        if (kind == 'light' and not group['target']) or kind is None:
            coord_errors = sorted({f['meta'].get('coord_error') for f in group['frames'] if f['meta'].get('coord_error')})
            if group.get('plate_problem'):
                reason = group['plate_problem']
                if coord_errors:
                    reason += '；' + '、'.join(coord_errors)
            elif coord_errors:
                reason = '、'.join(coord_errors)
            elif group['pointing']:
                reason = 'RA/DEC 指向在 J2000 星表比對半徑內找不到目標'
            else:
                reason = '拍攝標頭缺有效的 RA/DEC 指向'
            prompt = '請提供拍攝目標的目錄編號。' if kind == 'light' else '如果這批是光場，拍攝目標的目錄編號是什麼？'
            options = [dict(action='target', name=item['name'],
                            description=f'{item["name"]}（距解星中心 {item["distance_deg"]:.2f}°）')
                       for item in group.get('field_targets', [])]
            if options:
                prompt += '可選視野內的目錄天體，或直接輸入自訂名稱。'
            questions.add('target', reason, prompt, ['SETS.dir', 'STACKS.target'], [gid], options=options)
        filters = group_values(group, 'filter')
        if kind in {'light', 'flat', None} and len(filters) > 1:
            check(results, 'WARN', 'mixed_filters',
                  f'拍攝時是否更換濾鏡？{gid} 的 FILTER 標頭缺漏或不一致。', groups=[gid])

        failures = defaultdict(list)
        conflicts = defaultdict(list)
        for frame in group['frames']:
            if frame['time_error']:
                failures[frame['time_error']].append(frame)
            observed_kind, named = frame['kind_header_normalized'], frame['kind_name']
            if observed_kind and named and observed_kind != named:
                conflicts[frame['meta']['kind_header'], named].append(frame)
        for reason, members in failures.items():
            labels = sorted({str(frame['meta'].get('time_label')) for frame in members if frame['meta'].get('time_label')})
            description = f'，標頭原值 {labels[0]}' if labels else ''
            if len(labels) > 1:
                description += f' 至 {labels[-1]}'
            time_source = 'FITS DATE-OBS（UTC）' if group['format'] == 'fits' else 'EXIF（相機當地時間 UTC+8）'
            check(results, 'WARN', 'capture_time',
                  f'相機時鐘可能不準。{gid} 的 {time_source} {reason}{description}，'
                  f'{format_ranges(ranges(members))}。', groups=[gid])
        if failures:
            questions.add('night', '相機時鐘可能不準或標頭缺拍攝時間', '請提供實際拍攝晚（台灣當地 YYMMDD）。',
                          ['NIGHT', 'SETS.night'], [gid])
        else:
            check(results, 'OK', 'capture_time',
                  f'{gid} 的拍攝時間在有效範圍內，台灣當地拍攝晚為 {group["capture_night"]}（YYMMDD）。',
                  groups=[gid])
        for (raw_label, name_label), members in conflicts.items():
            check(results, 'WARN', 'kind_conflict',
                  f'拍攝軟體可能把影像寫成錯誤的類型。{gid} 的 IMAGETYP 為 {raw_label}，'
                  f'檔名或資料夾判為 {KINDS[name_label]}。{format_ranges(ranges(members))}。',
                  groups=[gid], kind_header=raw_label, kind_name=name_label)
        if conflicts:
            questions.add('kind', 'FITS IMAGETYP 與檔名或資料夾的類型相互矛盾', '請確認這組實際是哪種影像。',
                          ['SETS.kind', 'SETS.dir'], [gid])


def build_questions(groups, results, questions, source):
    group_questions(groups, results, questions)
    by_id = {group['id']: group for group in groups}
    for result in results:
        ids = result['groups']
        if result['status'] == 'STOP' and ids:
            fields = ['SETS.review', 'SETS.exclude']
            if result['code'] == 'binning_mismatch':
                fields.insert(0, 'SETS.binning')
                if any(by_id[gid]['kind'] == 'light' for gid in ids):
                    fields.append('LIGHTSETS.dark')
            questions.add(result['code'], result['message'],
                          '輸入 exclude 排除整組，也可指定 exclude:原因；若要逐張處理，請編輯草稿。',
                          fields, ids)

    sessions = defaultdict(list)
    for group in groups:
        sessions[group['night'], group['rig'], group['camera'] if not group['rig'] else None].append(group)
    for (night, rig, camera), members in sessions.items():
        scope = f'{night or "拍攝晚待填"}／{rig or camera or "器材待填"}'
        filter_groups = [group for group in members if group['kind'] in {'light', 'flat', None}
                         and (None in group_values(group, 'filter') or len(group_values(group, 'filter')) > 1)]
        if filter_groups:
            is_raw = all(group['format'] == 'raw' for group in filter_groups)
            reason = ('EXIF 缺可辨識的外接濾鏡資訊。' if is_raw else
                      '有光場或平場的 FITS FILTER 標頭缺少或不一致。')
            questions.add('filter', reason, f'用了哪個濾鏡？請提供 rigs.py 登記的名稱（{"、".join(FILTERS)}）。',
                          ['SETS.filter', 'LIGHTSETS.filter'], [group['id'] for group in filter_groups], scope=scope)
        questions.add('site', '標頭缺拍攝地點名稱。', '拍攝地點是哪裡？', ['SITE'],
                      [group['id'] for group in members], scope=scope)
    calibration.plan_calibration(groups, source, results, questions)
    return list(questions.items.values())


def ingest(path, *, now=None):
    source = path.expanduser().resolve()
    now = now or datetime.now(timezone.utc)
    results = []
    targets, catalog, target_errors = load_targets()
    for error in target_errors:
        check(results, 'WARN', 'target_read', error)
    frames, non_astronomy, derived, unreadable = scan(source, now, targets, catalog, results)
    groups = make_groups(frames, targets, catalog)
    output = report.create_output(now.astimezone(TAIWAN))
    if groups:
        measure_raw_groups(groups, output, results)
        astrometry.solve_groups(groups, output, targets, catalog, results)
        assign_calibration_nights(groups, results)
        attach_by_camera_clock(groups, results)
        header_checks(results, frames, groups)
        measure_groups(results, groups)
    else:
        check(results, 'WARN', 'no_frames', '請確認輸入路徑是否包含可讀的原始天文影像。')
    questions = build_questions(groups, results, Questions(), source)
    ordering = {'STOP': 0, 'WARN': 1, 'OK': 2}
    results.sort(key=lambda item: ordering[item['status']])
    observing = [group for group in groups if group['kind'] == 'light']
    plan = dict(version=1, source=str(source), generated_utc=now.isoformat(), groups=groups,
                non_astronomy=non_astronomy, derived_fits=derived, unreadable=unreadable,
                nights=sorted({group['night'] for group in groups if group['night']}),
                observing_nights=sorted({group['night'] for group in observing if group['night']}),
                rigs=sorted({group['rig'] for group in groups if group['rig']}),
                cameras=sorted({group['camera'] for group in groups if group['camera']}),
                targets=sorted({group['target'] for group in groups if group['target']}),
                checks=results, questions=questions)
    report.write_reports(plan, output)
    return plan, output


def print_summary(plan, output):
    print(f'原始影像 {len(plan["groups"])} 組、{sum(group["count"] for group in plan["groups"])} 張；'
          f'衍生 FITS {len(plan["derived_fits"])} 個、非天文檔 {len(plan["non_astronomy"])} 個、'
          f'標頭讀取失敗 {len(plan["unreadable"])} 個。')
    print('晚（YYMMDD，台灣 UTC+8）：' + ('、'.join(plan['nights']) or '待填') +
          '；光場拍攝晚：' + ('、'.join(plan['observing_nights']) or '待填或未辨識光場'))
    print('相機：' + ('、'.join(plan['cameras']) or '待填') + '；器材：' + ('、'.join(plan['rigs']) or '待填') +
          '；目標：' + ('、'.join(plan['targets']) or '待填'))
    counts = {status: sum(item['status'] == status for item in plan['checks']) for status in ('STOP', 'WARN')}
    print(f'STOP {counts["STOP"]} 項，WARN {counts["WARN"]} 項，問題 {len(plan["questions"])} 題。')
    for group in plan['groups']:
        if group['format'] != 'raw' and not (group.get('plate_solution') or group.get('plate_problem')):
            continue
        kind = KINDS.get(group['kind'], '類型待確認')
        if group.get('kind_source'):
            kind += f'（{group["kind_source"]}）'
        first, last = (Path(group['frames'][index]['path']).name for index in (0, -1))
        names = first if first == last else f'{first} 至 {last}'
        message = f'{names}，{group["count"]} 張，{kind}'
        if solved := group.get('plate_solution'):
            message += (f'，解星 J2000 {solved["ra_deg"]:.6f}°、{solved["dec_deg"]:+.6f}°，'
                        f'{solved["pixel_scale_arcsec_px"]:.4f} 角秒／px')
        if group['target']:
            message += f'，目標 {group["target"]}'
        if problem := group.get('plate_problem'):
            message += f'，待確認（{problem}）'
        print(message + '。')
    for path in sorted(output.iterdir()):
        print(path)
