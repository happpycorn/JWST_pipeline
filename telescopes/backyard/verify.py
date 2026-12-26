"""把 Siril 疊合實績與清單、序列及 FITS 標頭交叉比對。"""

import math
import re

from . import qc, report
from .astrometry import read_solution
from .fitsio import read_header
from .headers import number, read_meta
from .targets import load_targets

STACKED = re.compile(r'\b(\d+) images? (?:have|has) been stacked\b', re.I)
INTEGRATED = re.compile(r'\bIntegration of (\d+) images?\b', re.I)
REJECTION = re.compile(r'Pixel rejection in channel #(\d+):\s*([\d.]+)\s*%\s*-\s*([\d.]+)\s*%', re.I)


def close_enough(first, second, count):
    # FITS 曝光欄位可能四捨五入至毫秒。
    return math.isclose(first, second, rel_tol=1e-5, abs_tol=max(0.01, count * 0.001))


def target_metadata(engine):
    stack = engine.stack
    existing, catalog, _ = load_targets()
    for source, entries in (('既有 target.json', existing), ('內建目標表 catalog/targets.csv', catalog)):
        match = next((entry for entry in entries if stack.target.casefold() in
                      {entry['name'].casefold(), *(alias.casefold() for alias in entry['aliases'])}), None)
        if match:
            return {field: match[field] for field in ('aliases', 'ra_deg', 'dec_deg')} | {
                'name': stack.target, 'coordinate_system': 'J2000', 'source': source}
    for channel in stack.channels:
        try:
            solution = read_solution(engine.linear(channel))
        except ValueError:
            continue
        return {field: solution[field] for field in ('ra_deg', 'dec_deg', 'coordinate_system')} | {
            'name': stack.target, 'aliases': [], 'source': f'Siril {channel} 成品 WCS'}
    for sid in stack.sources.values():
        if solution := stack.night.groups.get(sid, {}).get('plate_solution'):
            return {field: solution[field] for field in ('ra_deg', 'dec_deg', 'coordinate_system')} | {
                'name': stack.target, 'aliases': [], 'source': solution['source']}
    return dict(name=stack.target, aliases=[], ra_deg=None, dec_deg=None,
                coordinate_system='J2000', source='待解星或補入目標表')


def exposure_values(engine, files):
    values = []
    converted = {}
    for lid, rows in engine.state['calibrate']['data'].items():
        frames = qc.frames_of(engine.folder('calibrate', lid), 'light')
        converted[lid] = {filename: frames[index] for index, filename in rows}
    for lid, name in files:
        real = read_meta(converted[lid][name])['exposure_s']
        if real is None:
            return None
        values.append(real)
    return values


def check_channel(engine, channel, declared, excluded, inputs, converted):
    stack, state = engine.stack, engine.state
    metrics = state['qc']['data'][channel]
    applied = state['apply']['data'][channel]
    selected = state['select']['data'][channel]
    log = state['stack']['data'][channel]
    path = engine.linear(channel)
    final, _ = read_header(path)
    integrated, _ = read_header(engine.folder('stack') / f'{channel}.fits')
    failures = []
    count_evidence = {}
    for label, pattern in (('疊合完成日誌', STACKED), ('Integration 日誌', INTEGRATED)):
        matches = {int(value) for value in pattern.findall(log)}
        if len(matches) > 1:
            failures.append(f'{channel} {label}出現多種張數')
        if matches:
            count_evidence[label] = min(matches)
    for stage, header in [('疊合 FITS', integrated), ('成品 FITS', final)]:
        if stage == '成品 FITS' and not stack.dual:
            continue
        for name in ('STACKCNT', 'NCOMBINE'):
            if name in header:
                value = number(header[name])
                if type(value) is not int or value <= 0:
                    failures.append(f'{channel} {stage} {name} 張數格式有誤')
                else:
                    count_evidence[f'{stage} {name}'] = value
    if not count_evidence:
        failures.append(f'{channel} 缺少實際疊入張數')
    if len(set(count_evidence.values())) > 1:
        failures.append(f'{channel} 的日誌與 FITS 疊入張數不一致')
    actual = next(iter(count_evidence.values()), None)
    registered, kept = metrics['registered'], metrics['kept']
    if declared - excluded != inputs or inputs != converted or converted != metrics['total']:
        failures.append(f'{channel} 宣告、排除、輸入、轉檔與登錄序列的張數鏈不一致')
    if registered != converted:
        failures.append(f'{channel} 有 {converted - registered} 張對位失敗')
    if kept != selected or kept != applied['available'] or kept != len(applied['used']) or kept != actual:
        failures.append(f'{channel} QC、select、套用登錄與實際疊入張數不一致')
    if set(applied['used']) != set(metrics['keep_numbers']):
        failures.append(f'{channel} 套用登錄的幀編號與 QC 不符')
    layers = 3 if stack.night.camera.get('bayerpat') and not stack.dual else 1
    if (applied.get('layers', [layers]) != [layers] or integrated.get('NAXIS3', 1) != layers
            or final.get('NAXIS3', 1) != layers):
        failures.append(f'{channel} 成品通道數有誤，預期 {layers} 個通道')
    predicted = sum(stack.night.sets[stack.sources[lid]]['exposure_s'] for lid, _ in metrics['keep_files'])
    exposures = exposure_values(engine, metrics['keep_files'])
    measured = sum(exposures) if exposures is not None and actual == kept else None
    if actual is not None and actual != kept and exposures and len(set(exposures)) == 1:
        measured = actual * exposures[0]
    if actual == kept and exposures is None:
        failures.append(f'{channel} 轉檔後的 FITS 缺少單張曝光，無法匯入總曝光')
    if measured is not None and not close_enough(predicted, measured, kept):
        failures.append(f'{channel} night.py 與輸入 FITS 的曝光總和不一致')
    header_exposure = {}
    for stage, header in [('疊合 FITS', integrated), ('成品 FITS', final)] if stack.dual else [('成品 FITS', final)]:
        for name in ('LIVETIME', 'EXPTIME'):
            if name not in header:
                continue
            value = number(header[name])
            form = '總曝光'
            if (name == 'EXPTIME' and value is not None and exposures
                    and all(close_enough(value, exposure, 1) for exposure in exposures)):
                form = '單張曝光'
            elif measured is not None and (value is None or not close_enough(value, measured, kept)):
                failures.append(f'{channel} {stage} {name} 與疊入總曝光不一致')
            header_exposure[f'{stage} {name}（{form}）'] = value
    if stack.dual:
        output_scale = metrics['scale_arcsec_px']
    else:
        native = engine.native_scale()
        drizzle = stack.recipe['drizzle']['scale'] if stack.recipe['combine'] == 'drizzle' else 1
        output_scale = native * stack.bins / drizzle if native else None
    return dict(declared=declared, excluded=excluded, inputs=inputs, converted=converted,
                registered=registered, kept=kept, selected=selected, applied=len(applied['used']),
                actual=actual, count_evidence=count_evidence, predicted_s=predicted, measured_s=measured,
                header_exposure=header_exposure, failures=failures,
                rejection=REJECTION.findall(log), output_scale_arcsec_px=output_scale,
                shape=[final.get('NAXIS1'), final.get('NAXIS2')], version=engine.read_version(log))


def verify(engine):
    stack = engine.stack
    sets = [stack.night.sets[sid] for sid in stack.sources.values()]
    declared = sum(entry['count'] for entry in sets)
    excluded = sum(len(entry.get('exclude', {})) for entry in sets)
    inputs = sum(len(list(engine.input_folder('lights', lid).glob('f_*'))) for lid in stack.lids)
    converted = sum(len(rows) for rows in engine.state['calibrate']['data'].values())
    channels = {channel: check_channel(engine, channel, declared, excluded, inputs, converted)
                for channel in stack.channels}
    return dict(channels=channels, target=target_metadata(engine),
                fail=any(data['failures'] for data in channels.values()))


def line_scale(value):
    return f'{value:.5f} 角秒／px' if value is not None else '未量測'


def fwhm(value, scale):
    if value is None:
        return '未量測'
    angle = f'{value * scale:.3f} 角秒' if scale is not None else '角秒值未量測'
    return f'{value:.3f} px／{angle}'


def markdown(engine, channel, result):
    stack, state = engine.stack, engine.state
    data, target = result['channels'][channel], result['target']
    quality = state['qc']['data'][channel]
    failures = [failure for info in result['channels'].values() for failure in info['failures']]
    lines = [f'# {stack.out_stem(channel)}', '']
    if failures:
        lines[:0] = ['**FAIL**：' + '、'.join(failures), '']
    lines += [f'拍攝晚 {stack.night.data["NIGHT"]}（YYMMDD，台灣 UTC+8），'
              f'地點 {stack.night.data["SITE"]}，器材 {stack.night.data["RIG"]}，濾鏡 {stack.filter}。'
              f' Siril {data["version"] or state["register"].get("data") or "版本未記錄"}。',
              f'成品 {data["shape"][0]} × {data["shape"][1]} px，通道 {channel}。']
    if target['ra_deg'] is not None:
        lines.append(f'目標 {target["name"]} 的座標為 J2000 赤經 {target["ra_deg"]:.6f}°、'
                     f'赤緯 {target["dec_deg"]:+.6f}°（十進位度，來源 {target["source"]}）。')
    else:
        lines.append(f'目標 {target["name"]}，J2000 座標 {target["source"]}。')
    lines += ['', '## 張數與曝光', '',
              report.table_row(['階段', '張數（張）']), report.table_row(['---', '---:'])]
    chain = dict(宣告='declared', 排除='excluded', 輸入='inputs', 轉檔成功='converted', 對位成功='registered',
                 QC保留='kept', Siril選取='selected', 套用登錄='applied', 實際疊入='actual')
    lines.extend(report.table_row([label, data[name]]) for label, name in chain.items())
    lines += ['', '張數來源：' + ('、'.join(f'{k} {v} 張' for k, v in data['count_evidence'].items()) or '缺少實際紀錄') + '。',
              f'保留幀的宣告曝光加總 {data["predicted_s"]:g} 秒。']
    if data['measured_s'] is not None:
        lines.append(f'依轉檔 FITS 逐幀加總的實際疊入曝光 {data["measured_s"]:g} 秒。')
    lines.extend(f'- {key} {val:g} 秒。' if val is not None else f'- {key} 無法讀取。'
                 for key, val in data['header_exposure'].items())
    lines += ['', '## 品質與尺度', '',
              f'原生尺度 {line_scale(engine.native_scale())}（binning 1），採集 binning {stack.bins} 倍；'
              f'成品像素 {line_scale(data["output_scale_arcsec_px"])}。']
    if stack.dual:
        lines.append(f'Ha 只來自 R 像素（每 2×2 一個），實際取樣約為成品像素的 2 倍'
                     f'（{line_scale(2 * quality["scale_arcsec_px"]) if quality["scale_arcsec_px"] else "未量測"}）；'
                     f'OIII 來自 G、B 像素。')
    lines += [f'FWHM 在對位序列上量（序列像素 {line_scale(quality["scale_arcsec_px"])}）：'
              f'對位成功幀中位數 {fwhm(quality["median_px"], quality["scale_arcsec_px"])}，'
              f'保留幀中位數 {fwhm(quality["median_kept_px"], quality["scale_arcsec_px"])}；'
              f'QC 門檻 {fwhm(quality["threshold_px"], quality["scale_arcsec_px"])}，'
              f'穩健 σ {fwhm(quality["sigma_px"], quality["scale_arcsec_px"])}。']
    if data['rejection']:
        lines.extend(f'- 像素拒絕率，Siril 通道 {index}（0 起算），低側 {low}%，高側 {high}%。'
                     for index, low, high in data['rejection'])
    else:
        lines.append('Siril 日誌缺像素拒絕比例。')
    lines.extend(f'- QC 提醒：{note}' for note in quality['notes'])
    lines += ['', '## 配方', '', report.table_row(['項目', '生效值', 'night.py 覆寫']),
              report.table_row(['---', '---', '---'])]
    lines.extend(report.table_row([key, val, stack.overrides.get(key, '—')]) for key, val in stack.recipe.items())
    lines += ['', '## 主檔', '', report.table_row(['編號', '類型', '來源', '路徑', '原因', '主檔檢查']),
              report.table_row(['---'] * 6)]
    checks = state['mastercheck']['data']
    lines.extend(report.table_row([*row, checks[row[0]]]) for row in engine.masters.report_rows())
    lines += ['', '## 拍攝與檢查', '',
              '冷卻設定值取自 night.py。CCD-TEMP 是感光元件實測值。DATE-OBS 為 UTC。', '',
              report.table_row(['輸入組', '曝光（秒／張）', 'GAIN（相機刻度）', 'ISO', 'OFFSET（相機刻度）',
                                '冷卻設定（°C）', 'CCD-TEMP（°C）', 'DATE-OBS（UTC）', 'FITS CFA／列順序']),
              report.table_row(['---'] * 9)]
    for sid in dict.fromkeys([*stack.sources.values(), *(entry['frames'] for entry in engine.masters.entries.values()
                                                        if entry.get('frames') in stack.night.sets)]):
        settings = stack.night.sets[sid]
        frames = [dict(meta=read_meta(path)) for path in stack.night.used(sid)]
        temp = report.series_range(frames, 'ccd_temp_c')
        dates = report.series_range(frames, 'date_obs_utc')
        cfa = sorted({f'{f["meta"].get("bayerpat") or "—"}／{f["meta"].get("roworder") or "—"}' for f in frames})
        lines.append(report.table_row([sid, *(settings.get(field) for field in
                     ('exposure_s', 'gain', 'iso', 'offset', 'temp_set_c')),
                     report.format_range(temp), report.format_range(dates), '、'.join(cfa)]))
    lines += ['', '### 排除清單', '']
    exclusions = [(sid, name, reason) for sid in stack.sources.values()
                  for name, reason in stack.night.sets[sid].get('exclude', {}).items()]
    originals = {sid: stack.original_names(lid) for lid, sid in stack.sources.items()}
    lines.extend(f'- {sid}／{originals[sid].get(name, name)}：{reason}' for sid, name, reason in exclusions)
    if not exclusions:
        lines.append('無。')
    lines += ['', '### WARN 與放行', '']
    warnings = {item['id']: item for item in stack.night.plan.get('checks', []) if item['status'] == 'WARN'}
    warnings.update({item['id']: item for item in stack.night.results if item['status'] in {'WARN', '已放行'}})
    lines.extend(f'- {item["status"]} {item["id"]}：{item["message"]}'
                 + (f' 放行原因：{item["accepted_reason"]}。' if 'accepted_reason' in item else '')
                 for item in warnings.values())
    if not warnings:
        lines.append('無。')
    lines += ['', '### 使用者回答', '']
    answers = stack.night.plan.get('answers', {})
    questions = {question['id']: question['prompt'] for question in stack.night.plan.get('questions', [])}
    lines.extend(f'- {qid} {questions.get(qid, "")} {answer["value"]}（{answer["date"]}）'
                 for qid, answer in sorted(answers.items()))
    lines.extend(f'- {".".join(fields)} = {read_answer(stack.night.data, fields)}（{note}）'
                 for fields, note in stack.night.draft.notes.items() if '使用者回答' in note)
    if not answers and not any('使用者回答' in note for note in stack.night.draft.notes.values()):
        lines.append(f'- SITE = {stack.night.data["SITE"]}，濾鏡 {stack.filter}。')
    lines += ['', '## 階段耗時', '',
              report.table_row(['階段', '耗時（秒）']), report.table_row(['---', '---:'])]
    lines.extend(report.table_row([stage, f'{state[stage]["seconds"]:.2f}'])
                 for stage in stack.stages if stage in state and 'seconds' in state[stage])
    return '\n'.join(lines) + '\n'


def read_answer(data, fields):
    for field in fields:
        data = data[field]
    return str(data).replace('\n', ' ')
