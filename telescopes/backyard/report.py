"""輸出盤點、檢查、待答問題與一晚的 Python 草稿。"""

from collections import defaultdict
import json
from pathlib import Path
from pprint import pformat
import re

from .rigs import CAMERAS

from . import config, limits
from .checks import display, format_ranges

FILL = '<<填>>'
LABELS = {'light': '光場', 'dark': '暗場', 'flat': '平場', 'flatdark': '平場暗場', 'bias': '偏壓場'}
DESTINATIONS = {'dark': 'Darks/', 'flat': 'Flats/', 'flatdark': 'FlatDarks/', 'bias': 'Biases/'}


def text_cell(value):
    return display(value).replace('|', r'\|').replace('\n', ' ').replace('\r', ' ')


def table_row(items):
    return '| ' + ' | '.join(map(text_cell, items)) + ' |'


def format_range(values, unit=''):
    if not values:
        return None
    first, last = values
    return f'{first}{unit}' if first == last else f'{first}{unit} 至 {last}{unit}'


def series_range(frames, key):
    values = [frame['meta'][key] for frame in frames if frame['meta'].get(key) is not None]
    return [min(values), max(values)] if values else None


def inventory(plan):
    columns = ['組', '來源資料夾', '檔名區間與張數', '張數（張）', '類型', '曝光（秒）', 'GAIN（相機刻度）',
               'ISO（感光度）', 'OFFSET（相機刻度）', 'XBINNING（倍）', '尺寸（px）', 'CCD-TEMP（°C）',
               'Canon 機身溫度（°C）', 'UTC 時間', '台灣當地時間（UTC+8）', '拍攝晚（YYMMDD）',
               '歸屬晚（YYMMDD）', '目標',
               'FITS 指向 RA／DEC（J2000，°）', '解星 RA／DEC（J2000，°）', '解星尺度（角秒／px）',
               '與星表中心距離（°）', '相機', '器材', '焦距標頭（mm）']
    lines = ['# 原始影像盤點', '', f'輸入路徑 `{plan["source"]}`。', '',
             'FITS 的時間來自 DATE-OBS（UTC）。相機原始檔的 UTC 時間由 EXIF 相機時間按台灣 UTC+8 換算。'
             '相機原始檔的尺寸優先採用 Siril 的 CFA FITS 實測，未匯入時列出相機標頭尺寸。',
             'RA／DEC 是標頭指向，與星表比對所得的目標須視指向精度確認。', '',
             table_row(columns), table_row(['---'] * len(columns))]
    for group in plan['groups']:
        s = group['settings']
        point = group['pointing']
        solved = group.get('plate_solution')
        matched = group['target_match']
        kind = LABELS.get(group['kind'])
        if group.get('kind_source'):
            kind = f'{kind}（{group["kind_source"]}）'
        lines.append(table_row([
            group['id'], '、'.join(group['folders']), format_ranges(group['ranges']), group['count'],
            kind, format_range(group['exposure_range_s']), s['gain'], s['iso'], s['offset'], s['xbinning'],
            (s['width'], s['height']) if s['width'] is not None and s['height'] is not None else None,
            format_range(series_range(group['frames'], 'ccd_temp_c')),
            format_range(series_range(group['frames'], 'camera_temp_c')),
            format_range(group['utc_range']), format_range(group['local_range']),
            group['capture_night'], group['night'], group['target'],
            f'{point["ra_deg"]:.5f}／{point["dec_deg"]:+.5f}' if point else None,
            f'{solved["ra_deg"]:.5f}／{solved["dec_deg"]:+.5f}' if solved else None,
            f'{solved["pixel_scale_arcsec_px"]:.4f}' if solved else None,
            f'{matched["distance_deg"]:.3f}' if matched else None,
            group['camera'], group['rig'], format_range(series_range(group['frames'], 'focallen_mm')),
        ]))
    for title, entries in (
        ('衍生 FITS', [f'`{item["path"]}`（{item["reason"]}）' for item in plan['derived_fits']]),
        ('標頭讀取失敗', [f'`{path}`' for path in plan['unreadable']]),
        ('非天文檔', [f'`{path}`' for path in plan['non_astronomy']]),
    ):
        lines.extend(['', f'## {title}（{len(entries)} 個）', ''])
        lines.extend(f'- {entry}' for entry in entries)
        if not entries:
            lines.append('無。')
    return '\n'.join(lines) + '\n'


def group_labels(groups):
    return {g['id']: f"`{g['id']}`（{'、'.join(Path(folder).name for folder in g['folders'])}）" for g in groups}


def labeled_message(result, labels):
    text = result['message']
    ids = [gid for gid in result['groups'] if gid in labels]
    if not ids:
        return text
    pattern = '|'.join(re.escape(gid) for gid in sorted(ids, key=len, reverse=True))
    seen = set()

    def replace(match):
        seen.add(match[0])
        return labels[match[0]]

    text = re.sub(rf'(?<![\w`])(?:{pattern})(?![\w`])', replace, text)
    remaining = '、'.join(labels[gid] for gid in ids if gid not in seen)
    return f'{text} 涉及 {remaining}。' if remaining else text


def checks_report(plan):
    lines = ['# 盤點檢查', '']
    labels = group_labels(plan['groups'])
    for status in ('STOP', 'WARN', 'OK', '已放行'):
        results = [result for result in plan['checks'] if result['status'] == status]
        lines.extend([f'## {status}（{len(results)} 項）', ''])
        lines.extend(f"- **{status}** `{result['id']}` {labeled_message(result, labels)}"
                     + (f" 放行原因：{result['accepted_reason']}" if 'accepted_reason' in result else '')
                     for result in results)
        if not results:
            lines.append('無。')
        lines.append('')
    lines.extend([
        '## 門檻與單位', '',
        f'- 焦距差最多 {limits.FOCAL_MATCH_FRAC:.0%}（相對於登記焦距，mm）。',
        f'- 既有目標的比對半徑為 {limits.TARGET_MATCH_DEG:g}°。內建星表取此值與天體半長徑中較大者。',
        f'- 同組的有效拍攝時間相隔超過 {limits.SESSION_GAP_H:g} 小時即分段。'
        f'以台灣 UTC+8 中午 {limits.NIGHT_BOUNDARY_H}:00 換晚，{limits.MIN_CAPTURE_YEAR} 年以前與未來的時間列為異常。',
        f'- 曝光分組及配對的容許差為 {limits.EXPOSURE_TOL_FRAC:.0%}（相對於最短曝光，秒）。'
        '每張曝光標頭保留原值。',
        f'- 校正檔優先歸給拍攝晚同相機的光場，否則歸給相差 {limits.CALIBRATION_NIGHT_DAYS} 天內最近的光場晚。',
        f'- 暗場與光場的 CCD-TEMP 中位數差門檻為 {limits.TEMP_MATCH_C:g} °C，優先比對同設定的暗場。',
        f'- 每組均勻抽至多 {limits.SAMPLE_FRAMES} 張。尺寸推算整數 binning 時容許 {limits.BIN_INFER_FRAC:.0%} 的邊緣差異。',
        f'- 暗場／偏壓的底值差門檻為 {limits.PEDESTAL_TOL_ADU:g} ADU。'
        f'暗場中位數高出參考底值 {limits.LIGHT_VS_DARK_ADU:g} ADU 且有飽和像素，列為疑似誤標。',
        f'- 平場取影像中央寬與高各 {limits.FLAT_CENTER_FRAC:.0%}。去底值後的亮度低於 {limits.FLAT_WARN_LOW_FRAC:.0%}'
        f' 或高於 {limits.FLAT_WARN_HIGH_FRAC:.0%} 警告，高於 {limits.FLAT_STOP_HIGH_FRAC:.0%} 停止。',
        '- 像素統計使用原始整數 ADU。FITS 像素先套用 BSCALE／BZERO，Siril 浮點像素再按正規化比例換算。',
        f'- 原始檔暗場的中位數高於黑位須低於 {limits.DARK_MAX_ABOVE_BLACK:g} ADU，'
        f'高於黑位 {limits.DARK_BRIGHT_ABOVE_BLACK:g} ADU 的像素最多 {limits.DARK_BRIGHT_MAX_FRAC:.1%}。'
        f'符合暗場條件且曝光低於 {limits.BIAS_MAX_EXPOSURE_S:g} 秒時判為偏壓場。',
        f'- 原始檔平場的中央去黑位亮度須達可用範圍 {limits.RAW_FLAT_LOW_FRAC:.0%}–{limits.RAW_FLAT_HIGH_FRAC:.0%}，'
        f'中央九宮格中位數全幅差須低於去黑位中央中位數的 {limits.RAW_FLAT_VARIATION_FRAC:.0%}。',
        f'- 幀索引從 0 起算。Siril select 從 {limits.SELECT_BASE} 起算。',
    ])
    return '\n'.join(lines) + '\n'


def option_label(index):
    return chr(97 + index) if index < 26 else str(index + 1)


def questions_report(plan):
    answered = plan.get('answers', {})
    questions = [question for question in plan['questions'] if question['id'] not in answered]
    labels = group_labels(plan['groups'])
    lines = ['# 待確認問題', '']
    for question in questions:
        fields = '、'.join(f'`{field}`' for field in question['fields'])
        groups = question.get('scope') or '、'.join(labels[gid] for gid in question['groups'])
        reason = question['reason'].rstrip('。')
        for gid in question['groups']:
            reason = reason.replace(gid, '這一組') if reason.startswith(gid) or f'。{gid} ' in reason else reason
        options = ' '.join(f'({option_label(i)}) {item["description"]}。'
                           for i, item in enumerate(question.get('options', ())))
        choices = f' {options}' if options else ''
        lines.append(f'- **{question["id"]}**（{groups}）{question["prompt"]} '
                     f'{reason}。{choices} 答案填入 {fields}。')
    if not questions:
        lines.append('無。')
    if answered:
        lines.extend(['', '## 已回答', ''])
        lines.extend(f'- **{qid}** {value["date"]}，{text_cell(value["value"])}'
                     for qid, value in sorted(answered.items()))
    return '\n'.join(lines) + '\n'


def render_value(value):
    return pformat(value, width=88, compact=True, sort_dicts=False)


def field_line(name, value, note=None, *, indent='        '):
    suffix = f'  # {note}' if note else ''
    rendered = render_value(value).replace('\n', '\n' + indent)
    return f'{indent}{name}={rendered},{suffix}'


def field_value(values):
    return next(iter(values)) if len(values) == 1 and None not in values else FILL


def draft_masters(groups, groups_by_id, by_draft, pending_kind, note_for):
    own_ids = {group['id'] for group in groups}
    refs = {reference['id']: reference for group in groups if group['id'] not in pending_kind
            for reference in group['calibration'].values() if reference}
    lines = []
    for group in groups:
        gid, kind = group['id'], group['kind']
        if kind not in DESTINATIONS or gid in pending_kind:
            continue
        master = f'master_{gid}'
        refs.pop(master, None)
        lines.extend([f'    {master!r}: dict(', field_line('frames', gid), field_line('kind', kind)])
        if kind == 'flat':
            calibrator = group['calibration'].get('calibrate_with')
            lines.append(field_line('calibrate_with', calibrator['id'] if calibrator else FILL,
                                    None if calibrator else note_for(gid, 'MASTERS.calibrate_with',
                                                                     '相符的平場暗場或偏壓主檔待確認')))
        lines.append('    ),')
    for mid, reference in refs.items():
        lines.extend([f'    {mid!r}: dict(', field_line('kind', reference['kind'])])
        if reference['source'] == 'library':
            lines.append(field_line('path', reference['path'], '來源為暗場資料庫索引'))
        elif reference['group'] not in own_ids:
            gid = reference['group']
            pair = groups_by_id[gid]
            lines.append(field_line('frames', gid))
            lines.append(field_line('source_manifest', by_draft[gid],
                                    f'{pair["night"] or "晚待填"} 的原始校正檔清單'))
        lines.append('    ),')
    return lines


def draft(night, rig, groups, plan, by_draft):
    lines = ['# 原始影像盤點草稿。請依 questions.md 補齊待填欄位，並處理 check.md 的異常。',
             '# 檔名相對於各組搬檔後的 dir。曝光以秒計，冷卻設定值以 °C 計。', '']
    question_by_group = defaultdict(dict)
    for question in plan['questions']:
        for gid in question['groups']:
            for field in question['fields']:
                question_by_group[gid].setdefault(field, []).append(question['id'])

    def note_for(gid, field, fallback):
        ids = question_by_group[gid].get(field, [])
        return f'{fallback}（{"、".join(ids)}）' if ids else fallback

    first_gid = groups[0]['id']
    lines.extend([
        f'NIGHT = {render_value(night or FILL)}' + ('' if night else '  # ' + note_for(first_gid, 'NIGHT', '標頭時間待確認')),
        f'RIG = {render_value(rig or FILL)}' + ('' if rig else '  # ' + note_for(first_gid, 'RIG', '器材待確認')),
        f'SITE = {render_value(FILL)}  # ' + note_for(first_gid, 'SITE', '拍攝地點需確認'),
        '', 'SETS = {',
    ])
    pending_kind = {gid for gid, fields in question_by_group.items() if 'SETS.kind' in fields}
    binning_stops = {gid for item in plan['checks'] if item['code'] == 'binning_mismatch' for gid in item['groups']}
    mixed = {gid for item in plan['checks'] if item['code'] == 'mixed_light_settings' for gid in item['groups']}
    groups_by_id = {group['id']: group for group in plan['groups']}
    lightsets, stacks, stack_ids = [], [], set()
    for group in groups:
        gid, kind, settings = group['id'], group['kind'], group['settings']
        kind_pending = gid in pending_kind
        directory = DESTINATIONS.get(kind)
        if kind == 'light' and group['target']:
            directory = f'Lights/{group["target"]}/'
        files = sorted(Path(frame['path']).name for frame in group['frames'])
        filt = field_value({frame['meta']['filter'] for frame in group['frames']})
        date_note = None if night else note_for(gid, 'SETS.night', '標頭時間待確認')
        if group['capture_night'] != night:
            date_note = f'拍攝晚 {group["capture_night"]}，歸給 {night}（YYMMDD，台灣 UTC+8）'
        lines.extend([
            f"    {gid!r}: dict(",
            field_line('dir', directory if directory and not kind_pending else FILL,
                       None if directory and not kind_pending else note_for(gid, 'SETS.dir', '確認類型及光場目標後填搬檔位置')),
            field_line('files', files),
            field_line('count', group['count'], '張'),
            field_line('kind', kind if kind and not kind_pending else FILL,
                       note_for(gid, 'SETS.kind', '影像類型待確認') if kind_pending else None),
            field_line('camera', group['camera'] or FILL,
                       None if group['camera'] else note_for(gid, 'SETS.camera', '相機機型或序號待確認')),
            field_line('night', night or FILL, date_note),
        ])
        if len(set(files)) != len(files):
            lines.append(field_line('rename', FILL, '來源檔案同名，待確認搬檔後的檔名'))
        camera = CAMERAS.get(group['camera'])
        cooled = camera.get('cooled') if camera else None
        unused = {'iso'} if cooled else {'gain', 'offset'} if cooled is False else set()
        for key, unit in [('exposure_s', '秒'), ('gain', 'GAIN 相機刻度'), ('iso', 'ISO 感光度'),
                          ('offset', 'OFFSET 相機刻度'), ('xbinning', 'XBINNING 倍率'),
                          ('width', '寬度 px'), ('height', '高度 px')]:
            if key in unused:
                continue
            value = settings[key] if settings[key] is not None else FILL
            name = {'xbinning': 'binning', 'width': 'width_px', 'height': 'height_px'}.get(key, key)
            if key == 'xbinning' and gid in binning_stops:
                value = FILL
                note = note_for(gid, 'SETS.binning', '標頭倍率與實測尺寸不符')
            elif key == 'exposure_s' and value != FILL and len(set(group['exposure_range_s'])) > 1:
                low, high = group['exposure_range_s']
                note = f'秒，首張標頭值，組內範圍 {low:g}–{high:g} 秒'
            else:
                note = unit if value != FILL else f'{unit}，標頭未記錄'
            lines.append(field_line(name, value, note))
        if cooled is not False:
            temp = group['temp_set_c']
            note = (f'{group["temp_set_source"]}（°C）' if temp is not None else
                    note_for(gid, 'SETS.temp_set_c', '冷卻設定值待確認（°C）'))
            lines.append(field_line('temp_set_c', temp if temp is not None else FILL, note))
        if kind in {None, 'light', 'flat'} or filt != FILL:
            lines.append(field_line('filter', filt, '來源為 FITS FILTER' if filt != FILL
                                    else note_for(gid, 'SETS.filter', '標頭缺少一致的 FILTER')))
        if 'SETS.review' in question_by_group[gid]:
            lines.append(field_line('review', FILL, note_for(gid, 'SETS.review', '先處理檢查異常')))
        exclude = FILL if 'SETS.exclude' in question_by_group[gid] else {}
        lines.extend([field_line('exclude', exclude, note_for(gid, 'SETS.exclude', '檔名對應排除原因')), '    ),'])
        if kind != 'light' or kind_pending:
            continue
        dark = group['calibration'].get('dark')
        flat = group['calibration'].get('flat')
        dark_note = ('同批設定相符的暗場' if dark['source'] == 'batch' else '來源為暗場資料庫索引') if dark else (
            note_for(gid, 'LIGHTSETS.dark', '先確認實際 binning' if gid in binning_stops else '主暗場配對待確認'))
        flat_note = '同晚唯一平場'
        if gid in binning_stops:
            flat_note += '，先處理光場的 binning STOP'
        lightsets.extend([
            f'    {gid!r}: dict(',
            field_line('frames', gid),
            field_line('filter', filt, '來源為 FITS FILTER' if filt != FILL
                       else note_for(gid, 'LIGHTSETS.filter', '標頭缺一致的 FILTER')),
            field_line('dark', dark['id'] if dark else FILL, dark_note),
            field_line('flat', flat['id'] if flat else FILL,
                       flat_note if flat else note_for(gid, 'LIGHTSETS.flat', '平場配對待確認')),
            '    ),',
        ])
        stack_id = f'stack_{group["target"]}' if group['target'] else f'stack_{gid}'
        if group['named_bins'] and group['named_bins'] > 1 and group['target']:
            stack_id += f'_bin{group["named_bins"]}'
        if stack_id in stack_ids:
            stack_id = f'stack_{gid}'
        stack_ids.add(stack_id)
        stacks.extend([
            f'    {stack_id!r}: dict(',
            field_line('rig', rig or FILL, None if rig else note_for(gid, 'STACKS.rig', '器材待確認')),
            field_line('target', group['target'] or FILL,
                       ('依解星座標比對星表' if group.get('plate_solution') else '依標頭 RA/DEC 指向比對星表')
                       if group['target'] else note_for(gid, 'STACKS.target', '拍攝目標待確認')),
            field_line('lightsets', [gid], '不可與不同 GAIN、ISO、曝光的組混用 noise 加權' if gid in mixed else None),
            field_line('recipe', 'auto', '依器材和濾鏡選擇配方'),
            '    ),',
        ])
    masters = draft_masters(groups, groups_by_id, by_draft, pending_kind, note_for)
    lines.extend(['}', '', 'MASTERS = {', *masters, '}', '', 'LIGHTSETS = {', *lightsets, '}',
                  '', 'STACKS = {', *stacks, '}', '', 'accept = {}  # 檢查編號對應放行原因', ''])
    return '\n'.join(lines)


def create_output(local_time):
    root = config.WORK / 'ingest'
    if root.is_symlink():
        raise ValueError(f'輸出資料夾不能是捷徑：{root}')
    root.mkdir(parents=True, exist_ok=True)
    timestamp = local_time.strftime('%Y%m%d_%H%M%S_%f')
    output = root / timestamp
    serial = 0
    while True:
        try:
            output.mkdir()
            break
        except FileExistsError:
            serial += 1
            output = root / f'{timestamp}_{serial}'
    return output


def write_reports(plan, output):
    groups = defaultdict(list)
    for group in plan['groups']:
        rig = group['rig']
        groups[group['night'], rig, group['camera'] if not rig else None].append(group)
    names = {}
    for (night, rig, camera) in groups:
        label = rig or '待填'
        if not rig and sum(key[0] == night and key[1] is None for key in groups) > 1:
            label = f'待填_{camera or "不明相機"}'
        names[night, rig, camera] = f'night_{night or "待填"}_{label}.py'
    by_draft = {group['id']: names[session] for session, members in groups.items() for group in members}
    for session, members in groups.items():
        night, rig, _ = session
        (output / names[session]).write_text(draft(night, rig, members, plan, by_draft), encoding='utf-8')
    plan['drafts'] = sorted(names.values())
    plan['group_drafts'] = by_draft
    (output / 'inventory.md').write_text(inventory(plan), encoding='utf-8')
    (output / 'check.md').write_text(checks_report(plan), encoding='utf-8')
    (output / 'questions.md').write_text(questions_report(plan), encoding='utf-8')
    (output / 'plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return output
