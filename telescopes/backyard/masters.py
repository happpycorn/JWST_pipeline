"""依序產生、自資料庫讀取或借用校正主檔。"""

import json
from pathlib import Path
import shutil

import numpy as np

from . import config
from .fitsio import read_image, write_image
from .manifest import write_text
from .mastercheck import adu_text, check_master
from .night import file_stamp, format_of, key, location, signature, within
from .review import valid_night
from .siril import path_arg
from .targets import normalize_name


def synth_master(source, dest, add_adu, offset=None):
    data, header = read_image(source)
    highest = float(np.max(data))
    if header['BITPIX'] != -32 or not np.isfinite(data).all() or highest > 1.5:
        raise ValueError(f'{source} 並非有效的 Siril float32 主檔（ADU／65535，最大值 {highest:.6g}），'
                         '請核對正規化與 BITPIX。')
    if offset is None:
        if type(header.get('OFFSET')) is not int:
            raise ValueError(f'{source} 沒有 OFFSET，請在 synth.offset 填入新 OFFSET（相機刻度）。')
        offset = header['OFFSET'] + add_adu
    if type(offset) is not int or offset < 0:
        raise ValueError('新 OFFSET 須為非負的相機刻度整數。')
    before = float(np.median(data)) * 65535
    data += np.float32(add_adu / 65535)
    header['OFFSET'] = offset
    for field in ('CHECKSUM', 'DATASUM'):
        header.pop(field, None)
    write_image(dest, data, header.items(), history=[
        f'{source.name}',
        f'OFFSET {offset}, {add_adu:+d} ADU ({add_adu:+d}/65535)',
    ])
    return f'中位數 {adu_text(before)} → {adu_text(float(np.median(data)) * 65535)}，OFFSET={offset}（相機刻度）。'


class Masters:
    def __init__(self, stack):
        self.stack = stack
        self.night = stack.night
        self.entries = {}
        for mid, entry in stack.master_ids.items():
            self.entries[mid] = self.describe(mid, entry)

    def describe(self, mid, entry):
        own = self.night.master_dir / f'{mid}.fits'
        kind = entry.get('kind')
        if kind not in {'dark', 'flat', 'bias', 'flatdark'}:
            raise ValueError(f'請核對 {mid} 的主檔類型 kind。')
        if 'library' in entry:
            relative = Path(entry['library'])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError(f'{mid} 的 library 須為 DarkLibrary 內相對路徑。')
            origin, path = '資料庫', within(config.DARKLIB / relative, config.DARKLIB)
        elif borrowed := entry.get('borrowed_from'):
            origin = '借用'
            if not entry.get('reason'):
                raise ValueError(f'{mid} 的 borrowed_from 請註明 reason。')
            old_path = entry.get('path')
            other_id = key(entry.get('borrowed_id', Path(old_path).stem if old_path else mid))
            if '/' in borrowed:
                parts = Path(borrowed).parts
                if len(parts) != 2 or parts[0].casefold() in config.RESERVED_DIRS:
                    raise ValueError(f'{mid} 的 borrowed_from 請填 <YYMMDD> 或 <目標>/<YYMMDD_器材>：{borrowed}。')
                path = config.ROOT / normalize_name(parts[0]) / 'Masters' / key(parts[1]) / f'{other_id}.fits'
            else:
                name = f'{borrowed}_{self.night.data["RIG"]}' if valid_night(borrowed) else key(borrowed)
                path = self.night.target_root / 'Masters' / name / f'{other_id}.fits'
        elif manifest := entry.get('source_manifest'):
            other = within(self.night.path / manifest, config.ROOT).resolve()
            if (other.name != 'night.py' or other.parent.parent.name != 'Raw'
                    or other.parent.parent.parent.parent != config.ROOT
                    or other.parent.parent.parent.name.casefold() in config.RESERVED_DIRS):
                raise ValueError(f'{mid} 的跨晚 night.py 路徑有誤。')
            origin = '借用'
            other_id = key(f'master_{entry["frames"]}')
            path = other.parent.parent.parent / 'Masters' / other.parent.name / f'{other_id}.fits'
        elif value := entry.get('path'):
            path = Path(value).expanduser().absolute()
            origin = '資料庫' if path.resolve().is_relative_to(config.DARKLIB.resolve()) else '指定'
        elif entry.get('made_by'):
            origin, path = '外部製作', own
        elif synth := entry.get('synth'):
            if (not isinstance(synth, dict) or type(synth.get('add_adu')) is not int
                    or not synth.get('base') or not synth.get('reason')):
                raise ValueError(f'{mid} 的 synth 請填來源 base、帶正負號的整數 add_adu 與 reason。')
            origin, path = '合成', own
        else:
            origin, path = '自疊', own
            if entry.get('frames') not in self.night.sets or not self.night.used(entry['frames']):
                raise ValueError(f'{mid} 缺少主檔原始影像或全部已排除，請核對 MASTERS.frames。')
        if origin in {'借用', '外部製作'}:
            location(path)
        if origin not in {'自疊', '合成'} and not path.is_file():
            hint = f'請先跑 {path.parent.name} 的 masters。' if origin == '借用' else '請核對主檔路徑。'
            raise ValueError(f'{mid} 找不到 {path}。{hint}')
        if origin in {'自疊', '合成'}:
            location(path)
            location(path.with_suffix('.json'))
        reason = entry.get('reason') or (entry.get('synth') or {}).get('reason') or entry.get('made_by')
        if origin == '借用' and not reason:
            reason = '沿用盤點草稿的跨晚校正來源'
        return dict(entry, path=path, origin=origin, reason=reason)

    def references(self, mid):
        entry = self.entries[mid]
        paths = self.night.used(entry['frames']) if entry['origin'] == '自疊' else []
        dependencies = []
        if entry['origin'] == '合成':
            dependencies.append(entry['synth']['base'])
        elif entry['origin'] == '自疊' and entry.get('calibrate_with'):
            dependencies.append(entry['calibrate_with'])
        return paths, dependencies

    def offset_for(self, mid):
        downstream = [self.night.sets[sid].get('offset') for lid, sid in self.stack.sources.items()
                      if self.night.lights[lid]['dark'] == mid]
        downstream.extend(self.night.sets[entry['frames']].get('offset') for entry in self.entries.values()
                          if entry.get('calibrate_with') == mid and entry.get('frames') in self.night.sets)
        offsets = {value for value in downstream if value is not None}
        synth = self.entries[mid]['synth']
        explicit = synth.get('offset', self.entries[mid].get('offset'))
        if explicit is not None:
            return explicit
        if len(offsets) > 1:
            raise ValueError(f'{mid} 對應多個 OFFSET，請核對主檔配對。')
        return next(iter(offsets), None)

    def fingerprints(self):
        expected = {}
        for mid, entry in self.entries.items():
            paths, dependencies = self.references(mid)
            generated = entry['origin'] in {'自疊', '合成'}
            context = self.night.sets.get(entry.get('frames'), {}) if paths else {}
            offset = self.offset_for(mid) if entry['origin'] == '合成' else None
            expected[mid] = signature([entry, context, [file_stamp(p) for p in paths], offset,
                                       [expected[d] for d in dependencies],
                                       None if generated else file_stamp(entry['path'])])
        return expected

    def alias(self, mid):
        return self.stack.inputs / 'master_refs' / f'{mid}.fits'

    def prepare(self):
        folder = location(self.stack.inputs / 'master_refs')
        folder.mkdir(parents=True, exist_ok=True)
        for mid, entry in self.entries.items():
            dest = self.alias(mid)
            if dest.is_symlink():
                if dest.readlink() == entry['path']:
                    continue
                dest.unlink()
            if dest.exists():
                raise ValueError(f'主檔捷徑位置已被占用：{dest}。')
            dest.symlink_to(entry['path'])

    def scripts(self, engine):
        for mid, entry in self.entries.items():
            if entry['origin'] != '自疊':
                continue
            paths, _ = self.references(mid)
            kind = 'dark' if entry['kind'] == 'flatdark' else entry['kind']
            farm = engine.farm('calibration', mid, paths)
            folder = engine.folder('masters', mid)
            link = 'link' if format_of(paths) == 'fits' else 'convert'
            lines = [f'cd {path_arg(farm)}', f'{link} {kind} -out={path_arg(folder)}',
                     f'cd {path_arg(folder)}', 'set32bits']
            out = path_arg(folder / 'master')
            if kind == 'flat':
                calibration = entry.get('calibrate_with')
                suffix = f' -bias={path_arg(self.alias(calibration))}' if calibration else ''
                lines += [f'calibrate flat{suffix}', f'stack pp_flat rej 3 3 -norm=mul -out={out}']
            else:
                lines.append(f'stack {kind} rej 3 3 -nonorm -out={out}')
            engine.script(f'masters_{mid}', lines, folder)

    def build(self, engine, force):
        fingerprints = self.fingerprints()
        for mid, entry in self.entries.items():
            origin, path = entry['origin'], entry['path']
            reason = entry['reason']
            if origin in {'自疊', '合成'}:
                cache = path.with_suffix('.json')
                paths, dependencies = self.references(mid)
                fingerprint = signature([fingerprints[mid], [file_stamp(self.entries[d]['path']) for d in dependencies]])
                old = json.loads(cache.read_text(encoding='utf-8')) if cache.is_file() else {}
                if force or not path.is_file() or old.get('fingerprint') != fingerprint or old.get('file') != file_stamp(path):
                    folder = engine.folder('masters', mid)
                    engine.reset(folder)
                    output = folder / 'master.fits'
                    if origin == '自疊':
                        engine.execute(f'masters_{mid}', folder)
                        reason = f'{entry["frames"]}，{len(paths)} 張'
                    else:
                        synth = entry['synth']
                        source = self.entries[synth['base']]['path']
                        detail = synth_master(source, output, synth['add_adu'], self.offset_for(mid))
                        reason = f'{synth["reason"]}。來源 {source}，{synth["add_adu"]:+d} ADU。{detail}'
                    if not output.is_file():
                        raise ValueError(f'{mid} 未產生 FITS，請查看 {engine.stack.logs}。')
                    path.parent.mkdir(parents=True, exist_ok=True)
                    scratch = location(path.with_suffix('.fits.part'))
                    shutil.copyfile(output, scratch)
                    scratch.replace(path)
                    write_text(cache, json.dumps(dict(fingerprint=fingerprint, file=file_stamp(path), reason=reason),
                                                 ensure_ascii=False) + '\n')
                else:
                    reason = old['reason']
            print(f'  {mid}（{origin}）{path}' + (f'，{reason}' if reason else ''), flush=True)
        return {mid: file_stamp(entry['path']) for mid, entry in self.entries.items()}

    def inspect(self):
        rows, problems = {}, []
        camera = self.night.camera
        sources = self.stack.sources.values()
        first = self.night.sets[next(iter(sources))]
        width = first.get('width_px') or camera['width'] // self.stack.bins
        height = first.get('height_px') or camera['height'] // self.stack.bins
        for mid, entry in self.entries.items():
            declared = self.night.sets.get(entry.get('frames'), {})
            ok, message = check_master(entry['path'], entry['kind'], camera, declared, (width, height))
            rows[mid] = message
            print(f'  {mid} {message}', flush=True)
            if not ok:
                problems.append(mid)
        if problems:
            raise ValueError('主檔檢查未通過，請核對黑位、影像尺寸、平場亮度與暗角：' + '、'.join(problems))
        return rows

    def report_rows(self):
        for mid, entry in self.entries.items():
            reason = entry['reason']
            if entry['origin'] in {'自疊', '合成'}:
                cache = entry['path'].with_suffix('.json')
                reason = json.loads(cache.read_text(encoding='utf-8')).get('reason', reason)
            yield mid, entry['kind'], entry['origin'], str(entry['path']), reason
