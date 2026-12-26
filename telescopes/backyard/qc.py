"""匯入 Siril 轉檔與序列結果，依 restack 規則挑幀。"""

import csv
from math import isfinite
from pathlib import Path
import re

from . import limits
from .seqfile import parse_seq, ranges, robust

CONVERSION_RE = re.compile(r"^'(.*)'\s*->\s*'.*?_(\d+)\.(?:fit|fits|fts)'", re.I)
CONVERSION_COUNT = re.compile(r'Conversion succeeded,\s*(\d+) file\(s\) created', re.I)


def frames_of(folder, base):
    pattern = re.compile(rf'^{re.escape(base)}_?(\d+)\.(?:fit|fits|fts)$', re.I)
    return {int(match[1]): path for path in sorted(folder.iterdir())
            if (match := pattern.fullmatch(path.name)) and path.is_file()} if folder.is_dir() else {}


def seq_path(folder, base):
    for name in (base + '_.seq', base + '.seq'):
        path = folder / name
        if path.is_file():
            return path
    raise ValueError(f'找不到 Siril 序列 {base}，請查看這一階段的紀錄：{folder}。')


def read_seq(folder, base):
    path = seq_path(folder, base)
    try:
        seq = parse_seq(path)
    except (IndexError, ValueError) as exc:
        raise ValueError(f'Siril 序列格式有誤，請重跑登錄或檢查紀錄：{path}。') from exc
    frames = seq['frames']
    if not frames or seq['nb'] != len(frames) or len({row['filenum'] for row in frames}) != len(frames):
        raise ValueError(f'Siril 序列的幀數或編號有誤，請檢查紀錄：{path}。')
    return seq


def conversion(folder, staged, transcript):
    order = {}
    record = folder / 'light_conversion.txt'
    actual = frames_of(folder, 'light')
    if record.is_file():
        for line in record.read_text(encoding='utf-8', errors='replace').splitlines():
            if match := CONVERSION_RE.match(line.strip()):
                name, index = Path(match[1]).name, int(match[2])
                if name in staged and index not in order:
                    order[index] = staged[name]
                else:
                    raise ValueError(f'轉檔紀錄含未匯入的檔名或重複序號：{record}，{line}。')
    reported = CONVERSION_COUNT.search(transcript)
    if not order or order.keys() != actual.keys() or len(set(order.values())) != len(order):
        raise ValueError(f'無法匯入轉檔檔名與序號，請核對 {record} 和轉檔紀錄。')
    if reported and int(reported[1]) != len(order):
        raise ValueError(f'轉檔紀錄的張數與 Siril 日誌不符，請核對 {record}。')
    return [[index, order[index].name] for index in sorted(order)]


def decide(seq, names, settings, originals):
    frames = seq['frames']
    if seq['layer'] < 0 or {f['filenum'] for f in frames} != names.keys():
        raise ValueError('無法匯入登錄資料，序列幀編號與轉檔清單不符，請重跑 register。')
    reg = [row for row in frames if row['reg']]
    if settings['enabled'] and len(reg) < min(10, len(frames)):
        raise ValueError(f'只有 {len(reg)} 張有登錄資料，請檢查 register 紀錄與星點。')
    med, sigma = robust([row['fwhm'] for row in reg])
    threshold = med + settings['k'] * sigma
    drop, keep = set(settings['drop_files']), set(settings['keep_files'])
    known = {label for lid, name in names.values() for label in (name, originals[lid].get(name, name))}
    notes = [f'qc.drop_files 或 qc.keep_files 找不到原檔名 {name}。' for name in sorted((drop | keep) - known)]
    for row in frames:
        lid, name = names[row['filenum']]
        display = originals[lid].get(name, name)
        row.update(lightset=lid, file=name, display=display, decision='保留', reason='')
        if not settings['enabled']:
            row['reason'] = '停用 QC'
        elif not row['reg']:
            row.update(decision='剔除', reason='對位失敗')
        elif name in drop or display in drop:
            row.update(decision='剔除', reason='手動剔除')
        elif row['fwhm'] > threshold and name not in keep and display not in keep:
            row.update(decision='剔除', reason='FWHM 超過門檻')
        if row['pos'] == seq['ref']:
            row.update(decision='保留', reason='參考幀')
    kept = [row for row in frames if row['decision'] == '保留']
    return frames, dict(total=len(frames), registered=len(reg), kept=len(kept), notes=notes,
                        median_px=finite(med), median_kept_px=finite(robust([row['fwhm'] for row in kept])[0]),
                        sigma_px=finite(sigma), threshold_px=finite(threshold),
                        keep_positions=[row['pos'] for row in kept],
                        keep_numbers=[row['filenum'] for row in kept],
                        keep_files=[[row['lightset'], row['file']] for row in kept])


def select_lines(base, total, keep):
    offset = limits.SELECT_BASE
    drop = set(range(total)) - set(keep)
    return [f'select {base} {offset} {total - 1 + offset}',
            *(f'unselect {base} {a + offset} {b + offset}' for a, b in ranges(drop))]


def finite(value):
    return value if isfinite(value) else None


def formatted(value, digits=5):
    return f'{value:.{digits}f}' if value is not None and isfinite(value) else ''


def frame_csv(path, stack, channel, rows, scale):
    columns = ['疊合編號', '通道', '幀位置（從 0 起算）', '光場組', '原檔名', '對位成功',
               'FWHM（序列 px）', 'FWHM（角秒，序列尺度）',
               '加權 FWHM（序列 px）', '圓度（無因次）', '星數（顆）', '背景（原始 ADU）',
               '背景（Siril 正規化）', '旋轉（度）', '決定', '原因']
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for row in rows:
            fwhm, bg = row['fwhm'], row['bg']
            # Siril 序列檔的背景值跟著序列的位元深度：32 位元序列是正規化值（ADU／65535，< 1），
            # 16 位元序列（intermediate_bits=16）直接是 ADU。正規化值不會超過 2，用它分辨兩種。
            bg_adu, bg_norm = ((bg, bg / 65535) if bg is not None and bg > 2 else
                               (bg * 65535 if bg is not None else None, bg))
            writer.writerow([stack, channel, row['pos'], row['lightset'], row['display'], int(row['reg']),
                             formatted(fwhm), formatted(fwhm * scale if scale else None), formatted(row['wfwhm']),
                             formatted(row['roundness']), row['nstars'], formatted(bg_adu, 0),
                             formatted(bg_norm, 7), formatted(row['rot_deg']), row['decision'], row['reason']])
