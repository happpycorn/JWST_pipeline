"""準備輸入、產生 Siril 腳本，並匯入各階段實際結果。"""

import csv
import os
import re
import shutil

from . import qc, siril
from .fitsio import read_header
from .manifest import write_text
from .masters import Masters
from .night import format_of, location

TIMEOUT_S = 12 * 3600


class Engine:
    def __init__(self, stack):
        self.stack = stack
        self.masters = Masters(stack)
        self.state = {}

    def folder(self, *parts):
        return location(self.stack.work.joinpath(*parts))

    def ensure(self, path):
        location(path).mkdir(parents=True, exist_ok=True)
        return path

    def reset(self, path):
        path = location(path)
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True)

    def input_folder(self, kind, name):
        return location(self.stack.inputs / kind / name)

    def farm(self, kind, name, paths):
        folder = self.ensure(self.input_folder(kind, name))
        file_format = format_of(paths)
        names = {f'f_{index:05d}{".fits" if file_format == "fits" else path.suffix.lower()}': path
                 for index, path in enumerate(paths, 1)}
        for prev in folder.glob('f_*'):
            if not prev.is_symlink():
                raise ValueError(f'輸入捷徑位置有一般檔案，請核對：{prev}。')
            if prev.name not in names or prev.readlink() != names[prev.name]:
                prev.unlink()
        for name, path in names.items():
            link = folder / name
            if not link.is_symlink():
                link.symlink_to(path)
        return folder

    def script(self, name, lines, folder):
        self.ensure(folder)
        self.ensure(self.stack.scripts)
        path = location(self.stack.scripts / f'{name}.ssf')
        write_text(path, siril.script_text(lines, folder))
        return path

    def execute(self, name, folder):
        script = location(self.stack.scripts / f'{name}.ssf')
        log = location(self.stack.logs / f'{name}.log')
        location(log.with_suffix('.ini'))
        code, transcript = siril.run_script(script.read_text(encoding='utf-8').splitlines(), folder, log,
                                           TIMEOUT_S, script_path=script)
        siril.require_success(code, transcript, log)
        return transcript

    def prepare(self, qc_data=None):
        for folder in (self.stack.work, self.stack.inputs, self.stack.logs, self.stack.scripts):
            self.ensure(folder)
        self.masters.prepare()
        self.masters.scripts(self)
        self.calibrate_scripts()
        self.sequence_scripts()
        self.select_scripts(qc_data)
        self.align_scripts()
        self.preview_script()
        if not self.stack.dual:
            for name in ('extract.ssf', 'align.ssf'):
                location(self.stack.scripts / name).unlink(missing_ok=True)

    def calibrate_scripts(self):
        stack = self.stack
        index_rows = []
        for lid, sid in stack.sources.items():
            paths = stack.night.used(sid)
            farm = self.farm('lights', lid, paths)
            output = self.ensure(self.folder('calibrate', lid))
            originals = stack.original_names(lid)
            index_rows.extend((lid, idx, name.name, originals.get(name.readlink().name, name.readlink().name),
                               str(name.readlink()))
                              for idx, name in enumerate(sorted(farm.glob('f_*'))))
            command = 'link' if format_of(paths) == 'fits' else 'convert'
            light = stack.night.lights[lid]
            cal = 'calibrate light ' + ' '.join(f'-{field}={siril.path_arg(self.masters.alias(light[field]))}'
                                                 for field in ('dark', 'flat'))
            if cosmetic := stack.recipe['cosmetic']:
                cal += f' -cc={cosmetic}'
            if stack.night.camera.get('bayerpat'):
                cal += ' -cfa'
                if stack.recipe['equalize_cfa']:
                    cal += ' -equalize_cfa'
                if stack.recipe['combine'] == 'debayer':
                    cal += ' -debayer'
            commands = [f'cd {siril.path_arg(farm)}', f'{command} light -out={siril.path_arg(output)}',
                        f'cd {siril.path_arg(output)}', f'set{stack.recipe["intermediate_bits"]}bits', cal]
            self.script(f'calibrate_{lid}', commands, output)
        with location(stack.inputs / 'files.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['光場組', '輸入順序（從 0 起算）', '捷徑檔名', '原檔名', 'Raw 路徑'])
            writer.writerows(index_rows)

    def calibrate(self):
        conversion = {}
        for lid, sid in self.stack.sources.items():
            folder = self.folder('calibrate', lid)
            self.reset(folder)
            script_name = f'calibrate_{lid}'
            log = self.execute(script_name, folder)
            farm = self.input_folder('lights', lid)
            staged = {path.name: path.readlink() for path in farm.glob('f_*')}
            try:
                converted = qc.conversion(folder, staged, log)
            except ValueError as exc:
                raise ValueError(f'{exc} 詳細紀錄 {self.stack.logs / (script_name + ".log")}。') from exc
            calibrated = qc.frames_of(folder, 'pp_light')
            if {number for number, _ in converted} != calibrated.keys():
                raise ValueError(f'{lid} 校正後的序號與轉檔檔案不符，請查看 {self.stack.logs / (script_name + ".log")}。')
            conversion[lid] = converted
        return conversion

    def merge_lines(self, folder):
        stack = self.stack
        if len(stack.lids) == 1:
            return []
        # restack 的 merge 輸入用相對路徑與 pp_light 名稱，輸出為 pp_lights。
        inputs = [os.path.relpath(self.folder('calibrate', lid) / 'pp_light', folder) for lid in stack.lids]
        return [f'merge {" ".join(inputs)} {stack.sequence}']

    def sequence_scripts(self):
        stack = self.stack
        if stack.dual:
            folder = self.ensure(self.folder('extract'))
            self.script('extract', [*self.merge_lines(folder), f'set{stack.recipe["intermediate_bits"]}bits',
                                    f'seqextract_HaOIII {stack.sequence} -resample=ha'], folder)
        register, apply, integrate = [], [], ['set32bits']
        framing = stack.recipe['framing']
        included = ' -filter-included' if stack.recipe['filter_included'] else ''
        for channel in stack.channels:
            folder = self.ensure(self.folder('register', channel))
            base = stack.base(channel)
            register.append(f'cd {siril.path_arg(folder)}')
            if not stack.dual:
                register.extend(self.merge_lines(folder))
            if findstar := stack.recipe['findstar']:
                register.append(f'setfindstar {findstar}')
            register.extend([f'register {base} -2pass', 'close'])
            command = f'seqapplyreg {base}'
            if stack.recipe['combine'] == 'drizzle':
                drizzle = stack.recipe['drizzle']
                command += (f' -drizzle -scale={drizzle["scale"]:g} -pixfrac={drizzle["pixfrac"]:g}'
                            f' -kernel={drizzle["kernel"]}')
                if flat := stack.drizzle_flat():
                    command += f' -flat={siril.path_arg(self.masters.alias(flat))}'
            bits = 32 if stack.recipe['combine'] == 'drizzle' else stack.recipe['intermediate_bits']
            if framing is not None:
                command += f' -framing={framing}'
            apply.extend([f'cd {siril.path_arg(folder)}', f'set{bits}bits',
                          command + included, 'close'])
            output = self.ensure(self.folder('stack')) / channel
            norm = stack.recipe['norm']
            cmd = f'stack r_{base} rej {stack.recipe["rejection"]} ' + ('-nonorm' if norm == 'none' else f'-norm={norm}')
            if weight := stack.recipe['weight']:
                cmd += f' -weight={weight}'
            if framing == 'max':
                cmd += ' -maximize'
            integrate.extend([f'cd {siril.path_arg(folder)}',
                              f'{cmd} -output_norm{included} -out={siril.path_arg(output)}', 'close'])
        self.script('register', register, self.folder('register'))
        self.script('apply', apply, self.folder('register'))
        self.script('stack', integrate, self.folder('register'))

    def copy_sequence(self, src, dst, base):
        # 複製序列的文字索引，讓登錄與 select 不會回寫上游。
        paths = qc.frames_of(src, base)
        if not paths:
            raise ValueError(f'找不到 {base} 的 FITS，請重跑上游階段：{src}。')
        for path in paths.values():
            (dst / path.name).symlink_to(path)
        for name in (f'{base}_.seq', f'{base}.seq'):
            if (src / name).is_file():
                shutil.copyfile(src / name, dst / name)
                break

    def extract(self):
        folder = self.folder('extract')
        self.reset(folder)
        if len(self.stack.lids) == 1:
            self.copy_sequence(self.folder('calibrate', self.stack.lids[0]), folder, self.stack.sequence)
        log = self.execute('extract', folder)
        for channel in self.stack.channels:
            if not qc.frames_of(folder, self.stack.base(channel)):
                raise ValueError(f'找不到 {channel} 的萃取 FITS，請查看 {self.stack.logs / "extract.log"}。')
        return self.read_version(log)

    def register(self):
        for channel in self.stack.channels:
            folder = self.folder('register', channel)
            self.reset(folder)
            if self.stack.dual:
                self.copy_sequence(self.folder('extract'), folder, self.stack.base(channel))
            elif len(self.stack.lids) == 1:
                self.copy_sequence(self.folder('calibrate', self.stack.lids[0]), folder, self.stack.sequence)
        log = self.execute('register', self.folder('register'))
        for channel in self.stack.channels:
            qc.read_seq(self.folder('register', channel), self.stack.base(channel))
        return self.read_version(log)

    def converted_names(self, sequence, channel):
        pairs = self.state['calibrate']['data']
        if len(pairs) == 1:
            return {idx: (lid, name) for lid, rows in pairs.items() for idx, name in rows}
        # merge 的 FITS 為各校正序列的捷徑，依實際連結核對幀的來源。
        if sequence['beg'] != 1:
            raise ValueError('merge 後的序列未從 1 起算，請核對登錄紀錄。')
        originals = {}
        for lid, rows in pairs.items():
            calibrated = qc.frames_of(self.folder('calibrate', lid), 'pp_light')
            originals.update({calibrated[index].resolve(): (lid, name) for index, name in rows})
        folder = self.folder('extract') if self.stack.dual else self.folder('register', channel)
        merged = qc.frames_of(folder, self.stack.sequence)
        ordered = {}
        for index, path in merged.items():
            if (original := originals.get(path.resolve())) is None:
                raise ValueError(f'無法匯入 merge 幀的來源，請核對 Siril 產生的 FITS 捷徑：{path}。')
            ordered[index] = original
        if len(ordered) != len(originals) or len(set(ordered.values())) != len(ordered):
            raise ValueError('merge 的 FITS 張數或來源重複，請核對 Siril 版本與紀錄。')
        return ordered

    def native_scale(self):
        return self.stack.rig['native_scale_arcsec_px']

    def measure_scale(self, channel):
        """對位序列的像素尺度（角秒／px）：FWHM px 都是在這個序列上量的。
        = 原生尺度 × binning × 校正後原圖寬 ÷ 序列圖寬。Siril 1.4.5 的 -resample=ha 會把 Ha 放大回原圖寬，
        所以雙窄頻的序列尺度等於原生尺度；不是靠假設，而是讀兩邊的 NAXIS1 實算。"""
        native = self.native_scale()
        if not native:
            return None
        input_scale = native * self.stack.bins
        if not self.stack.dual:
            return input_scale
        folder = self.folder('register', channel)
        frames = qc.frames_of(folder, self.stack.base(channel))
        header, _ = read_header(next(iter(frames.values())))
        lid = self.stack.lids[0]
        original = qc.frames_of(self.folder('calibrate', lid), 'pp_light')
        raw, _ = read_header(next(iter(original.values())))
        return input_scale * raw['NAXIS1'] / header['NAXIS1']

    def quality(self):
        folder = self.ensure(self.folder('qc'))
        details = {}
        for channel in self.stack.channels:
            seq = qc.read_seq(self.folder('register', channel), self.stack.base(channel))
            originals = {lid: self.stack.original_names(lid) for lid in self.stack.lids}
            rows, data = qc.decide(seq, self.converted_names(seq, channel), self.stack.recipe['qc'], originals)
            scale = self.measure_scale(channel)
            data.update(scale_arcsec_px=scale)
            qc.frame_csv(folder / f'{channel}_frames.csv', self.stack.name, channel, rows, scale)
            details[channel] = data
        self.select_scripts(details)
        return details

    def select_scripts(self, details):
        if not details:
            # 選擇範本只在實際 QC 資料可用時補上指令。
            self.script('select', ['# 請先用 pipe run --until qc 匯入實際 Siril 序列。'], self.stack.work)
            return
        lines = []
        for channel in self.stack.channels:
            info = details.get(channel)
            if not info:
                break
            folder = self.ensure(self.folder('register', channel))
            lines += [f'cd {siril.path_arg(folder)}',
                      *qc.select_lines(self.stack.base(channel), info['total'], info['keep_positions']), 'close']
        self.script('select', lines, self.stack.work)

    def select(self):
        self.execute('select', self.stack.work)
        counts = {}
        for channel in self.stack.channels:
            seq = qc.read_seq(self.folder('register', channel), self.stack.base(channel))
            actual = [row['pos'] for row in seq['frames'] if row['incl']]
            if actual != self.state['qc']['data'][channel]['keep_positions']:
                raise ValueError(f'{channel} 的 Siril 選擇旗標與 QC 不符，請核對 1 起算的 select 及 select.log。')
            counts[channel] = len(actual)
        return counts

    def apply(self):
        for channel in self.stack.channels:
            folder = self.folder('register', channel)
            base = 'r_' + self.stack.base(channel)
            for path in [*folder.glob(f'{base}*.fits'), *folder.glob(f'{base}*.seq')]:
                path.unlink()
            drizzle_temp = location(folder / 'drizztmp')
            if drizzle_temp.is_dir():
                shutil.rmtree(drizzle_temp)
        self.execute('apply', self.folder('register'))
        counts = {}
        for channel in self.stack.channels:
            folder = self.folder('register', channel)
            base = 'r_' + self.stack.base(channel)
            seq = qc.read_seq(folder, base)
            files = qc.frames_of(folder, base)
            chosen = [row['filenum'] for row in seq['frames'] if row['incl'] and row['filenum'] in files]
            layers = {read_header(path)[0].get('NAXIS3', 1) for path in files.values()}
            counts[channel] = dict(available=len(files), used=chosen, total=seq['nb'], layers=sorted(layers))
        return counts

    def integrate(self):
        folder = self.folder('stack')
        self.reset(folder)
        log = self.execute('stack', self.folder('register'))
        for channel in self.stack.channels:
            read_header(folder / f'{channel}.fits')
        blocks = re.split(r'(?m)^log: Running command: stack\s*$', log)
        if len(blocks) == len(self.stack.channels) + 1:
            return dict(zip(self.stack.channels, blocks[1:]))
        if len(self.stack.channels) == 1:
            return {self.stack.channels[0]: log}
        raise ValueError(f'無法按通道匯入疊合紀錄，請核對 {self.stack.logs / "stack.log"}。')

    def align_scripts(self):
        if not self.stack.dual:
            return
        folder = self.ensure(self.folder('align'))
        source = self.ensure(folder / 'src')
        self.script('align', ['set32bits', f'cd {siril.path_arg(source)}', f'link al -out={siril.path_arg(folder)}',
                              f'cd {siril.path_arg(folder)}', 'setref al 1',
                              'register al', 'seqapplyreg al -framing=current',
                              f'load {siril.path_arg(folder / "r_al_00001.fits")}',
                              f'save {siril.path_arg(folder / "Ha")}',
                              f'load {siril.path_arg(folder / "r_al_00002.fits")}',
                              f'save {siril.path_arg(folder / "OIII")}'], folder)

    def align(self):
        folder = self.folder('align')
        self.reset(folder)
        source = self.ensure(folder / 'src')
        for idx, channel in enumerate(self.stack.channels, 1):
            (source / f'al_{idx:05d}.fits').symlink_to(self.folder('stack') / f'{channel}.fits')
        self.execute('align', folder)
        return {channel: str(self.linear(channel)) for channel in self.stack.channels}

    def linear(self, channel):
        return self.folder('align' if self.stack.dual else 'stack') / f'{channel}.fits'

    def preview_script(self):
        folder = self.ensure(self.folder('preview'))
        path = siril.path_arg
        lines = ['set32bits']
        for channel in self.stack.channels:
            lines.append(f'load {path(self.linear(channel))}')
            if self.stack.dual:
                lines.extend(['subsky 1', f'save {path(folder / (channel + "_bg"))}'])
            lines.extend(['autostretch', 'resample 0.25', f'savejpg {path(folder / channel)} 90', 'close'])
        if self.stack.dual:
            ha, oiii = [path(folder / f'{channel}_bg.fits') for channel in self.stack.channels]
            hoo = path(folder / 'HOO.fits')
            lines.extend([f'rgbcomp {ha} {oiii} {oiii} -out={hoo}', f'load {hoo}',
                          'autostretch', 'resample 0.25', f'savejpg {path(folder / "HOO")} 90'])
        self.script('preview', lines, folder)

    def preview(self):
        folder = self.folder('preview')
        self.reset(folder)
        self.execute('preview', folder)
        return folder

    @staticmethod
    def read_version(transcript):
        version = re.search(r'Welcome to siril\s+([\w.\-]+)', transcript, re.I)
        return version[1] if version else None
