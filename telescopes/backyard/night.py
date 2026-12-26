"""載入正式夜間清單、重跑檢查，並建立各疊合的輸入計畫。"""

from hashlib import sha256
import json
from pathlib import Path
import re

from .recipes import settings as recipe_settings
from .rigs import CAMERAS, RIGS

from . import config, report
from .headers import FITS_EXTENSIONS, RAW_EXTENSIONS
from .manifest import Draft, placeholders
from .review import component, review, valid_night, valid_set_dir
from .targets import normalize_name

STAGES = ('masters', 'mastercheck', 'calibrate', 'extract', 'register', 'qc', 'select',
          'apply', 'stack', 'align', 'verify', 'publish')
EXTENSIONS = FITS_EXTENSIONS | RAW_EXTENSIONS


def key(value):
    if not isinstance(value, str) or not re.fullmatch(r'[\w][\w.+-]*', value):
        raise ValueError(f'編號含無效字元，請核對 night.py：{value!r}。')
    return value


def work_name(target):
    """目標在 Work/ 底下的資料夾名。Siril 的路徑不接受空白等字元，這類名稱改用底線並加短雜湊避免撞名。"""
    if re.fullmatch(r'[\w][\w.+-]*', target):
        return target
    return f'{re.sub(r"[^\w.+-]+", "_", target)}_{sha256(target.encode()).hexdigest()[:8]}'


def within(path, root):
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'路徑指向資料夾外，請核對路徑與捷徑：{path}。')
    return path


def location(path):
    # 寫入路徑不得經過捷徑，包含尚未建立的檔案。
    if not path.is_relative_to(config.ROOT) or path.resolve() != path:
        raise ValueError(f'寫入位置須在 PIPE_ROOT 內的一般路徑，請核對捷徑：{path}。')
    return path


def discover_nights():
    if not config.ROOT.is_dir():
        return []
    nights = []
    for target in sorted(config.ROOT.iterdir()):
        if not target.is_dir() or target.is_symlink() or target.name.casefold() in config.RESERVED_DIRS:
            continue
        raw = target / 'Raw'
        if not raw.is_dir() or raw.is_symlink():
            continue
        for night in sorted(raw.iterdir()):
            if night.is_dir() and not night.is_symlink() and (night / 'night.py').is_file():
                nights.append(night)
    return nights


def night_path(value):
    arg = Path(value).expanduser()
    if arg.is_absolute() or arg.exists():
        path = arg.absolute()
    elif len(arg.parts) == 2:
        path = config.ROOT / arg.parts[0] / 'Raw' / arg.parts[1]
    elif len(arg.parts) == 1:
        matches = [n for n in discover_nights() if n.name == arg.name]
        if len(matches) == 1:
            path = matches[0]
        elif len(matches) > 1:
            options = '、'.join(f'{m.parent.parent.name}/{m.name}' for m in matches)
            raise ValueError(f'多個目標包含 {value}，請改填 <目標>/<晚>：{options}。')
        else:
            raise ValueError(f'在 {config.ROOT} 下找不到 {value}，請輸入 <目標>/YYMMDD_器材 或完整夜間路徑。')
    else:
        path = arg.absolute()
    path = location(path)
    if (path.parent.name != 'Raw' or path.parent.parent.parent != config.ROOT
            or path.parent.parent.name.casefold() in config.RESERVED_DIRS or not path.is_dir()):
        raise ValueError(f'請指定 {config.ROOT}/<目標>/Raw/<YYMMDD_器材> 夜間資料夾：{value}。')
    return path


def signature(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()


def file_stamp(path):
    if not path.is_file():
        return None
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns, stat.st_ino]


def format_of(paths):
    formats = {'fits' if path.suffix.lower() in FITS_EXTENSIONS else 'raw' for path in paths}
    if len(formats) != 1:
        raise ValueError('同一個 SET 請使用單一影像格式，並至少保留一張。')
    return formats.pop()


class Night:
    def __init__(self, source):
        self.path = night_path(source)
        self.name = self.path.name
        self.draft = Draft(location(self.path / 'night.py'))
        self.data = self.draft.data
        fields = list(placeholders(self.data))
        if fields:
            raise ValueError('STOP 還有 <<填>> 欄位：' + '、'.join(fields))
        date, rig = self.data.get('NIGHT'), self.data.get('RIG')
        if not valid_night(date) or rig not in RIGS or self.name != f'{date}_{rig}':
            raise ValueError('STOP 請核對 NIGHT（台灣當地 YYMMDD）、RIG 和夜間資料夾名稱。')
        self.camera = CAMERAS[RIGS[rig]['camera']]
        self.target_root = location(self.path.parent.parent)
        self.target_name = self.target_root.name
        self.label = f'{self.target_name}/{self.name}'
        self.work = location(config.WORK / work_name(self.target_name) / self.name)
        self.master_dir = location(self.target_root / 'Masters' / self.name)
        self.plan, self.ingest_dir = self.formal_plan()
        self.sets = self.data['SETS']
        self.masters = self.data['MASTERS']
        self.lights = self.data['LIGHTSETS']
        self.stacks = self.data['STACKS']
        for table in (self.sets, self.masters, self.lights, self.stacks):
            for ident, fields in table.items():
                key(ident)
                if not isinstance(fields, dict):
                    raise ValueError(f'{ident} 請以字典填寫設定。')
        self.files = self.find_files()
        self.groups = {}
        self.results = []

    def formal_plan(self):
        journal = config.MOVE_LOG
        if not journal.is_file():
            return {}, None
        batches, matches, latest = {}, set(), None
        with journal.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                batch, event = row['batch'], row['event']
                if event == 'plan':
                    batches[batch] = row['ingest']
                elif event == 'operation' and row.get('kind') in {'manifest', 'existing_manifest'}:
                    if Path(row['destination']) == self.draft.path:
                        matches.add(batch)
                elif event == 'complete' and batch in matches:
                    latest = batch
                elif event in {'unmoved', 'rolled_back'} and batch == latest:
                    latest = None
        if not latest:
            return {}, None
        directory = location(Path(batches[latest]))
        if directory.parent != config.WORK / 'ingest':
            raise ValueError(f'盤點紀錄路徑有誤：{directory}。')
        metadata = directory / 'plan.json'
        if not metadata.is_file():
            return {}, None
        return json.loads(metadata.read_text(encoding='utf-8')), directory

    def find_files(self):
        files = {}
        occupied = set()
        for sid, settings in self.sets.items():
            if not valid_set_dir(settings.get('kind'), settings.get('dir')):
                # 舊草稿可能曾把整組未知類型放在未分類資料夾。
                if settings.get('dir') != 'Unsorted/' or len(settings.get('exclude', {})) != settings.get('count'):
                    kind, folder = settings.get('kind'), settings.get('dir')
                    expected = (report.DESTINATIONS.get(kind) or ('Lights/<目標>/' if kind == 'light' else None))
                    hint = '、'.join(f"kind='{k}' → {d}" for k, d in report.DESTINATIONS.items())
                    raise ValueError(f'STOP {sid}：kind={kind!r} 應放在 {expected or "（未知的 kind）"}，'
                                     f'但 dir={folder!r}。最常見的是 kind 寫錯：平場暗場要寫 kind=\'flatdark\'，'
                                     f'不是 bias。對照：{hint}、kind=\'light\' → Lights/<目標>/。')
            folder = within(self.path / settings['dir'], self.path)
            excluded = settings.get('exclude', {})
            names = settings.get('files')
            if names is None:
                names = sorted(path.name for path in folder.iterdir() if path.suffix.lower() in EXTENSIONS)
            if (not isinstance(names, (list, tuple)) or any(not component(name) for name in names)
                    or len(set(names)) != len(names) or type(settings.get('count')) is not int
                    or settings['count'] != len(names)):
                raise ValueError(f'STOP {sid} 的 count 或 files 不符，請確認是否少複製或放錯資料夾。')
            if (not isinstance(excluded, dict) or excluded.keys() - set(names)
                    or any(not isinstance(reason, str) or not reason.strip() for reason in excluded.values())):
                raise ValueError(f'STOP {sid} 的 exclude 須對應已宣告檔名與排除原因。')
            files[sid] = []
            for name in sorted(names):
                source = folder / name
                if not source.exists() and name in excluded and (self.path / 'Unsorted' / name).is_file():
                    source = self.path / 'Unsorted' / name
                if source.suffix.lower() not in EXTENSIONS or not source.is_file() or source.is_symlink():
                    raise ValueError(f'STOP {sid} 請確認是否少複製、放錯資料夾或用了捷徑：{source}。')
                if source in occupied:
                    raise ValueError(f'STOP 原始檔被兩個 SET 宣告：{source}。')
                occupied.add(source)
                files[sid].append(source)
        for folder in {self.path / entry['dir'] for entry in self.sets.values() if entry['dir'] != 'Unsorted/'}:
            extra = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS and p not in occupied)
            if extra:
                raise ValueError(f'STOP 資料夾有未宣告的原始檔，請核對 files 和 count：{folder}，{"、".join(extra)}。')
        return files

    def used(self, sid):
        excluded = self.sets[sid].get('exclude', {})
        return [path for path in self.files[sid] if path.name not in excluded]

    def check(self):
        groups = {group['id']: group for group in self.plan.get('groups', [])}
        draft = self.draft
        # 盤點記錄保留原檔名、檢查結果與解星。重跑時把來源改到 Raw。
        original_sets = draft.data['SETS']
        adjusted = {}
        use_plan = {}
        try:
            for sid, set_cfg in original_sets.items():
                adjusted[sid] = dict(set_cfg, files=[p.name for p in self.files[sid]], rename={})
                group = groups.get(sid, {})
                rename = set_cfg.get('rename', {})
                original_frames = {rename.get(f['path'], Path(f['path']).name): f for f in group.get('frames', [])}
                frames = []
                for path in self.files[sid]:
                    prior = original_frames.get(path.name, {})
                    frames.append(dict(prior, path=str(path), group=sid, camera=set_cfg.get('camera'),
                                       kind=set_cfg.get('kind'), night=prior.get('night', self.data['NIGHT']),
                                       format='fits' if path.suffix.lower() in FITS_EXTENSIONS else 'raw'))
                required = ('gain', 'iso', 'offset', 'xbinning', 'width', 'height', 'exposure_s')
                known = {field: group.get('settings', {}).get(field) for field in required}
                for field, manifest_field in (('xbinning', 'binning'), ('width', 'width_px'), ('height', 'height_px')):
                    if known[field] is None:
                        known[field] = set_cfg.get(manifest_field)
                self.groups[sid] = dict(group, id=sid, frames=frames, kind=set_cfg.get('kind'),
                                        camera=set_cfg.get('camera'), night=self.data['NIGHT'],
                                        rig=self.data['RIG'], folders=[set_cfg['dir']],
                                        format=frames[0]['format'] if frames else 'fits', settings=known,
                                        target=Path(set_cfg['dir']).name if set_cfg.get('kind') == 'light' else None,
                                        measurement=group.get('measurement', {}))
            draft.data['SETS'] = adjusted
            source = self.plan.get('ingest_checks', self.plan.get('checks', []))
            use_plan = {**self.plan, 'groups': list(self.groups.values()),
                        'ingest_checks': [item for item in source if not item['groups'] or
                                          set(item['groups']).intersection(self.sets)], 'checks': []}
            references = {m['source_manifest'] for m in self.masters.values() if m.get('source_manifest')}
            self.results = review(use_plan, [draft], extra_references=references, formal=True)
        finally:
            draft.data['SETS'] = original_sets
        stops = [item for item in self.results if item['status'] == 'STOP']
        if stops:
            raise ValueError('重新檢查有未放行的 STOP。\n' +
                             '\n'.join(f'STOP {item["id"]} {item["message"]}' for item in stops))

    def stack(self, name):
        return Stack(self, name)


class Stack:
    def __init__(self, night, name):
        self.night, self.name = night, key(name)
        stack = night.stacks[name]
        self.folder = location(night.work / name)
        self.work = location(self.folder / 'work')
        self.inputs = location(self.folder / 'inputs')
        self.scripts = location(self.folder / 'siril')
        self.logs = location(self.folder / 'logs')
        self.state_file = location(self.folder / 'state.json')
        self.stack = stack
        self.target = normalize_name(stack.get('target', ''))
        if self.target.casefold() in config.RESERVED_DIRS:
            raise ValueError(f'STOP {name} 的目標名稱不可使用系統保留資料夾：{self.target}。')
        self.target_dir = location(config.ROOT / self.target)
        self.stacks_dir = location(self.target_dir / 'Stacks')
        self.rig = RIGS[night.data['RIG']]
        if stack.get('rig', night.data['RIG']) != night.data['RIG']:
            raise ValueError(f'STOP {name} 的器材須與 NIGHT 的 RIG 相同。')
        self.lids = stack.get('lightsets', ())
        if not isinstance(self.lids, (list, tuple)) or not self.lids or len(set(self.lids)) != len(self.lids):
            raise ValueError(f'STOP {name} 的 lightsets 須為互異的光場組編號。')
        self.sources = {}
        filters = set()
        for lid in self.lids:
            light = night.lights.get(lid)
            sid = light.get('frames') if light else None
            if sid not in night.sets or night.sets[sid]['kind'] != 'light' or not night.used(sid):
                raise ValueError(f'STOP {lid} 的來源光場缺檔或已全數排除。')
            if sid in self.sources.values():
                raise ValueError(f'STOP {name} 重複引用光場 SET {sid}。')
            self.sources[lid] = sid
            set_filter = night.sets[sid].get('filter')
            light_filter = light.get('filter', set_filter)
            if set_filter and set_filter != light_filter:
                raise ValueError(f'STOP {lid} 的 SETS 與 LIGHTSETS 濾鏡不一致，請核對 C1、triband 或 none。')
            filters.add(light_filter)
        if len(filters) != 1:
            raise ValueError(f'STOP {name} 混用濾鏡，請分成不同疊合。')
        self.filter = filters.pop()
        self.recipe, self.overrides = recipe_settings(stack, night.camera, self.filter)
        self.bins = night.sets[next(iter(self.sources.values()))].get('binning', 1)
        self.check_lights()
        self.dual = self.recipe['combine'] == 'extract_haoiii'
        self.channels = ('Ha', 'OIII') if self.dual else ('RGB',)
        self.stages = [stage for stage in STAGES if self.dual or stage not in {'extract', 'align'}]
        self.sequence = 'pp_light' if len(self.lids) == 1 else 'pp_lights'
        self.master_ids = self.master_dependencies()

    def check_lights(self):
        groups = [self.night.sets[sid] for sid in self.sources.values()]
        exposures = [entry.get('exposure_s') for entry in groups]
        if any(type(value) not in (int, float) or not 0 < value < float('inf') for value in exposures):
            raise ValueError(f'STOP {self.name} 的曝光須填正數，單位為秒，請核對是否誤填毫秒。')
        camera = self.rig['camera']
        dimensions = {(entry.get('binning', 1), entry.get('width_px'), entry.get('height_px')) for entry in groups}
        if any(entry.get('camera', camera) != camera for entry in groups) or len(dimensions) != 1:
            raise ValueError(f'STOP {self.name} 混合相機、像素尺寸或 binning，請分成不同疊合。')
        if type(self.bins) is not int or self.bins < 1:
            raise ValueError(f'STOP {self.name} 的 binning 須填正整數倍率。')
        settings = {(entry.get('gain'), entry.get('iso'), entry['exposure_s']) for entry in groups}
        if self.recipe['weight'] == 'noise' and len(settings) > 1:
            raise ValueError(f'STOP {self.name} 光場組的 GAIN、ISO 或曝光（秒）不一致。'
                             'noise 比較正規化前的雜訊，請分開疊合，或在 night.py 另選 weight。')

    @property
    def count(self):
        return sum(len(self.night.used(sid)) for sid in self.sources.values())

    def base(self, channel):
        return f'{channel}_{self.sequence}' if self.dual else self.sequence

    def out_stem(self, channel):
        return f'{self.night.name}_{channel}_linear' if self.dual else f'{self.night.name}_linear'

    def original_names(self, lid):
        sid = self.sources[lid]
        return {dest: Path(origin).name for origin, dest in self.night.sets[sid].get('rename', {}).items()}

    def master_dependencies(self):
        ordered, checking = {}, set()

        def visit(mid):
            if mid is None or mid in ordered:
                return
            key(mid)
            if mid in checking or mid not in self.night.masters:
                raise ValueError(f'STOP MASTERS 主檔編號不存在或循環相依：{mid}。')
            checking.add(mid)
            master = self.night.masters[mid]
            if 'synth' in master:
                visit(master['synth'].get('base'))
            elif master.get('kind') == 'flat' and master.get('frames') and not master.get('borrowed_from'):
                visit(master.get('calibrate_with'))
            ordered[mid] = master
            checking.remove(mid)

        for lid in self.lids:
            light = self.night.lights[lid]
            for field in ('dark', 'flat'):
                if not light.get(field):
                    raise ValueError(f'STOP {lid} 缺少 {field} 主檔，請核對 LIGHTSETS。')
                visit(light[field])
                if ordered[light[field]]['kind'] != field:
                    raise ValueError(f'STOP {lid} 的 {field} 主檔類型有誤，請核對 LIGHTSETS 與 MASTERS。')
        if self.stack.get('flat'):
            visit(self.stack['flat'])
            if ordered[self.stack['flat']]['kind'] != 'flat':
                raise ValueError(f'STOP {self.name} 的 drizzle 權重主檔須為平場。')
        return ordered

    def drizzle_flat(self):
        if self.recipe['combine'] != 'drizzle' or not self.recipe['drizzle']['flat']:
            return None
        flats = {self.night.lights[lid]['flat'] for lid in self.lids}
        if explicit := self.stack.get('flat'):
            return explicit
        if len(flats) != 1:
            raise ValueError('drizzle 使用多組平場，請在 STACKS 指定 flat 作為權重主檔。')
        return flats.pop()
