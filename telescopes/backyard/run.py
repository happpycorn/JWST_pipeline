"""執行疊合、查詢斷點與清理工作檔。"""

from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import shutil
import time

from . import config, limits, publish as delivery, qc, verify
from .manifest import directory_lock, write_text
from .night import Night, discover_nights, file_stamp, key, location, signature, work_name
from .stacking import Engine

STATE_VERSION = 1


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def size_text(value):
    return f'{value / 1024**3:.2f} GiB（{value:,} 位元組）'


def reclaimable(paths):
    seen = {}
    for path in paths:
        if not path.is_dir() or path.is_symlink():
            continue
        for file in path.rglob('*'):
            if file.is_file() and not file.is_symlink():
                stat = file.stat()
                identity = (stat.st_dev, stat.st_ino)
                size, links, count = seen.get(identity, (stat.st_blocks * 512, stat.st_nlink, 0))
                seen[identity] = size, links, count + 1
    return sum(size for size, links, count in seen.values() if links <= count)


def clean_paths(folder):
    return [location(path) for name in ('inputs', 'work') if (path := folder / name).exists() and path.is_dir()]


def clean_stack(folder, yes):
    paths = clean_paths(folder)
    for path in paths:
        print(f'  {"清除" if yes else "可清除"} {path}，{size_text(reclaimable([path]))}。')
        if yes:
            shutil.rmtree(path)
    return len(paths)


def resolve_work(value):
    arg = Path(value).expanduser()
    if arg.is_absolute() or arg.exists():
        path = arg.resolve()
        if path.parent.name == 'Raw' and path.parent.parent.parent == config.ROOT:
            return location(config.WORK / work_name(path.parent.parent.name) / path.name)
    parts = arg.parts
    if len(parts) == 2:
        return location(config.WORK / work_name(parts[0]) / key(parts[1]))
    if len(parts) == 1:
        name = key(parts[0])
        matches = []
        if config.WORK.is_dir():
            for target in sorted(config.WORK.iterdir()):
                if not target.is_dir() or target.is_symlink() or target.name in {'ingest', '.move_records'}:
                    continue
                candidate = target / name
                if candidate.is_dir() and not candidate.is_symlink():
                    matches.append(location(candidate))
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            options = '、'.join(f'{m.parent.name}/{m.name}' for m in matches)
            raise ValueError(f'多個目標包含工作資料夾 {value}，請改填 <目標>/<晚>：{options}。')
    raise ValueError(f'找不到該晚的工作資料夾：{value}。請輸入 <目標>/<晚> 或夜間路徑。')


def clean(value, yes):
    folder = resolve_work(value)
    if not folder.is_dir() or folder.name == 'ingest':
        raise ValueError(f'找不到該晚的工作資料夾：{folder}。')
    with directory_lock(folder):
        stacks = [stack for stack in sorted(folder.iterdir()) if stack.is_dir() and not stack.is_symlink()
                  and ((stack / 'state.json').is_file() or (stack / 'siril').is_dir())]
        paths = [path for stack in stacks for path in clean_paths(stack)]
        total = reclaimable(paths)
        for stack in stacks:
            clean_stack(stack, yes)
        print(f'{"已清除" if yes else "預演，使用 --yes 可清除"} {len(paths)} 個工作資料夾，{size_text(total)}。')


def stage_fingerprints(engine):
    stack, night = engine.stack, engine.stack.night
    cfg = stack.recipe
    source = {lid: [night.sets[sid], night.lights[lid], [file_stamp(p) for p in night.files[sid]]]
              for lid, sid in stack.sources.items()}
    settings = dict(
        masters=engine.masters.fingerprints(),
        mastercheck=[night.data['RIG'], stack.bins],
        calibrate=[source, stack.lids, *(cfg[key] for key in ('intermediate_bits', 'cosmetic', 'equalize_cfa')),
                   cfg['combine'] == 'debayer'],
        extract=cfg['intermediate_bits'],
        register=[cfg['findstar'], stack.dual, stack.sequence],
        qc=[cfg['qc'], stack.rig['native_scale_arcsec_px'], stack.bins],
        select=1,
        apply=[cfg['combine'], cfg['drizzle'] if cfg['combine'] == 'drizzle' else None, cfg['framing'],
               stack.drizzle_flat(), cfg['filter_included']],
        stack=[cfg[key] for key in ('rejection', 'norm', 'weight')],
        align='Ha',
        verify=[night.data['SITE'], stack.target, stack.overrides, night.data.get('accept'),
                night.plan.get('answers'), night.plan.get('ingest_checks'), list(night.draft.notes.items())],
        publish=stack.target_dir,
    )
    fingerprints = {}
    previous = STATE_VERSION
    for stage in stack.stages:
        previous = fingerprints[stage] = signature([previous, settings[stage]])
    return fingerprints


def load_state(engine):
    path = engine.stack.state_file
    if path.is_file():
        data = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(data, dict):
            raise ValueError(f'斷點狀態格式有誤：{path}。')
        return data
    return {}


def save_state(engine):
    write_text(engine.stack.state_file, json.dumps(engine.state, ensure_ascii=False, allow_nan=False, indent=2) + '\n')


def artifacts(engine, stage, stored):
    stack, work = engine.stack, engine.folder
    if stage == 'masters':
        return stored == {mid: file_stamp(entry['path']) for mid, entry in engine.masters.entries.items()}
    if stage == 'calibrate':
        return all(len(qc.frames_of(work('calibrate', lid), 'pp_light')) == len(rows) and
                   len(qc.frames_of(work('calibrate', lid), 'light')) == len(rows)
                   for lid, rows in stored.items())
    if stage in {'extract', 'register'}:
        return all(qc.frames_of(work('extract') if stage == 'extract' else work('register', ch), stack.base(ch))
                   for ch in stack.channels)
    if stage == 'qc':
        return all((work('qc') / f'{ch}_frames.csv').is_file() for ch in stack.channels)
    if stage == 'apply':
        return all(len(qc.frames_of(work('register', ch), f'r_{stack.base(ch)}')) == stored[ch]['available']
                   for ch in stack.channels)
    if stage == 'stack':
        return all((work('stack') / f'{ch}.fits').is_file() for ch in stack.channels)
    if stage == 'align':
        return all(engine.linear(ch).is_file() for ch in stack.channels)
    if stage == 'publish':
        return ((stack.target_dir / 'target.json').is_file()
                and stored['files'] == [file_stamp(path) for _, _, path in delivery.outputs(stack)])
    return True


def states(engine, fingerprints):
    state, stack = engine.state, engine.stack
    publish = state.get('publish', {})
    retained = (publish.get('fingerprint') == fingerprints['publish'] and not publish.get('stale')
                and publish.get('completed_at') and not publish['data']['fail']
                and artifacts(engine, 'publish', publish['data']))
    stale = False
    missing = False
    rows = {}
    for stage in stack.stages:
        record = state.get(stage, {})
        if record and (record.get('stale') or record.get('fingerprint') != fingerprints[stage]):
            stale = True
        if stale:
            rows[stage] = 'stale'
        elif not record:
            rows[stage] = 'todo'
        elif not record.get('completed_at'):
            rows[stage] = 'partial'
            missing = True
        elif (missing or not artifacts(engine, stage, record.get('data'))) and not (
                retained and stage not in {'masters', 'publish'}):
            missing = True
            rows[stage] = 'partial'
        elif stage in {'verify', 'publish'} and record['data']['fail']:
            rows[stage] = 'FAIL'
        else:
            rows[stage] = 'done'
    return rows


def drizzle_space(engine, completed):
    stack = engine.stack
    if stack.recipe['combine'] != 'drizzle':
        return 0
    camera = stack.night.camera
    first = stack.night.sets[next(iter(stack.sources.values()))]
    width = first.get('width_px', camera['width'] // stack.bins)
    height = first.get('height_px', camera['height'] // stack.bins)
    scale = stack.recipe['drizzle']['scale']
    state = engine.state
    selected = state['qc']['data'][stack.channels[0]]['kept'] if completed.get('qc') == 'done' else stack.count
    # restack 實測：RGB float32 12 B／px，另加三張 8 位元權重圖 3 B／px。
    drizzle = selected * width * height * 15 * scale * scale
    converted_and_calibrated = stack.count * width * height * (2 + stack.recipe['intermediate_bits'] // 8)
    return int(drizzle + (0 if completed['calibrate'] == 'done' else converted_and_calibrated))


def space_check(engine, rows):
    formula = drizzle_space(engine, rows)
    if not formula:
        return
    needed = int(formula * limits.DISK_MARGIN)
    remaining = shutil.disk_usage(config.ROOT).free
    if needed <= remaining:
        return
    alternatives = []
    for target_work in sorted(config.WORK.iterdir()) if config.WORK.is_dir() else ():
        if not target_work.is_dir() or target_work.is_symlink() or target_work.name in {'ingest', '.move_records'}:
            continue
        for night in sorted(target_work.iterdir()):
            if not night.is_dir() or night.is_symlink():
                continue
            folders = [folder for folder in night.iterdir() if folder.is_dir() and not folder.is_symlink()
                       and (folder / 'state.json').is_file()]
            candidates = [path for folder in folders for path in clean_paths(folder)]
            if candidates:
                label = f'{target_work.name}/{night.name}'
                alternatives.append(f'python -m telescopes.backyard clean {label} --yes 可清除 {size_text(reclaimable(candidates))}'
                                    f'（{", ".join(str(p) for p in candidates)}）')
    tips = '\n'.join(alternatives) or '目前 Work 沒有可清除的疊合中間檔（0 位元組）。'
    raise ValueError(f'磁碟空間不足。Drizzle 峰值需要 {size_text(needed)}（公式 {size_text(formula)} × 餘裕 '
                     f'{limits.DISK_MARGIN:g}），剩餘 {size_text(remaining)}。\n'
                     f'選項一：用 clean 騰出空間。{tips}\n'
                     "選項二：在 night.py 此 STACK 設定 combine='debayer'，再重新執行。")


def remaining_steps(engine, rows, until, redo):
    stages = engine.stack.stages
    if until and until not in stages or redo and redo not in stages:
        raise ValueError(f'{engine.stack.name} 的配方階段為 {" → ".join(stages)}，請核對 --until 或 --redo。')
    end = stages.index(until) + 1 if until else len(stages)
    start = next((index for index, stage in enumerate(stages[:end]) if rows[stage] not in {'done', 'FAIL'}), end)
    if redo:
        requested = stages.index(redo)
        if requested >= end:
            raise ValueError('--redo 的階段在 --until 之後，請核對執行範圍。')
        start = min(start, requested)
    if start < end and start > stages.index('calibrate'):
        required = stages.index('calibrate')
        if not artifacts(engine, 'calibrate', engine.state.get('calibrate', {}).get('data', {})) or not engine.stack.work.is_dir():
            start = required
    return stages[start:end]


def stage_counts(stage, data, default):
    if stage == 'masters':
        return f'主檔 {len(data)} 張'
    if stage == 'mastercheck':
        return f'已檢查主檔 {len(data)} 張'
    if stage == 'calibrate':
        return f'轉檔並校正 {sum(map(len, data.values()))} 張'
    fields = {'qc': 'kept', 'apply': 'available'}
    if stage in fields:
        return '、'.join(f'{channel} {values[fields[stage]]} 張' for channel, values in data.items())
    if stage == 'select':
        return '、'.join(f'{channel} {count} 張' for channel, count in data.items())
    if stage == 'verify':
        return '、'.join(f'{channel} {values["actual"] if values["actual"] is not None else "未匯入"} 張'
                         for channel, values in data['channels'].items())
    return f'輸入清單 {default} 張'


def run_stack(engine, until, scripts_only, redo, keep_work):
    stack = engine.stack
    engine.state = load_state(engine)
    fingerprints = stage_fingerprints(engine)
    rows = states(engine, fingerprints)
    steps = remaining_steps(engine, rows, until, redo)
    qc_data = engine.state['qc']['data'] if rows.get('qc') == 'done' and 'qc' not in steps else None
    if scripts_only:
        engine.prepare(engine.state['qc']['data'] if rows.get('qc') == 'done' and not redo else None)
        print(f'{stack.name} 腳本已寫入 {stack.scripts}。QC 匯入實際序列後會補上選擇指令。')
        return False
    replace = redo == 'stack' or engine.state.get('replace_fingerprint') == fingerprints['publish']
    if 'publish' in steps and delivery.collisions(stack) and not (replace or delivery.pending(stack).is_dir()):
        raise ValueError(f'{stack.target_dir} 已有同名成品。確認發佈新版時，請用 --redo stack。')
    if redo == 'stack':
        engine.state['replace_fingerprint'] = fingerprints['publish']
    if 'apply' in steps:
        space_check(engine, rows)
    if not steps:
        if rows.get('publish') in {'done', 'FAIL'}:
            delivery.finish(stack)
        failed = rows.get('verify') == 'FAIL'
        print(f'{stack.name} {"FAIL，請查閱成品報告與 status。" if failed else "已完成指定階段。"}')
        return failed
    engine.prepare(qc_data)
    for stage in stack.stages[stack.stages.index(steps[0]):]:
        if stage in engine.state:
            engine.state[stage]['stale'] = True
    save_state(engine)
    actions = dict(masters=lambda: engine.masters.build(engine, redo == 'masters'),
                   mastercheck=engine.masters.inspect, calibrate=engine.calibrate, extract=engine.extract,
                   register=engine.register, qc=engine.quality, select=engine.select, apply=engine.apply,
                   stack=engine.integrate, align=engine.align, verify=lambda: verify.verify(engine),
                   publish=lambda: delivery.publish(engine, replace))
    count = stack.count
    for stage in steps:
        start = time.monotonic()
        began = timestamp()
        print(f'{began} 開始 {stack.name}／{stage}（輸入清單 {count} 張）', flush=True)
        engine.state[stage] = dict(fingerprint=fingerprints[stage], started_at=began)
        save_state(engine)
        try:
            data = actions[stage]()
        except (OSError, ValueError) as exc:
            engine.state[stage].update(error=str(exc), seconds=round(time.monotonic() - start, 3))
            save_state(engine)
            print(f'{timestamp()} 中止 {stack.name}／{stage}（輸入清單 {count} 張）。', flush=True)
            raise
        seconds = round(time.monotonic() - start, 3)
        engine.state[stage].update(completed_at=timestamp(), seconds=seconds, data=data)
        if stage == 'publish':
            engine.state.pop('replace_fingerprint', None)
        save_state(engine)
        if stage == 'publish':
            delivery.finish(stack)
        failed = stage in {'verify', 'publish'} and data['fail']
        print(f'{timestamp()} 結束 {stack.name}／{stage}（{stage_counts(stage, data, count)}，{seconds:.2f} 秒'
              f'{"，FAIL，請查閱報告與紀錄" if failed else ""}）', flush=True)
    failed = engine.state.get('verify', {}).get('data', {}).get('fail', False)
    if steps[-1] == 'publish' and not failed and not keep_work:
        clean_stack(stack.folder, True)
    return failed


def run(value, stacks=(), until=None, scripts_only=False, redo=None, keep_work=False):
    night = Night(value)
    requested = list(dict.fromkeys(stacks or night.stacks))
    if not requested or set(requested) - night.stacks.keys():
        raise ValueError(f'請用 --stack 選擇已宣告的疊合：{"、".join(night.stacks)}。')
    engines = [Engine(night.stack(name)) for name in requested]
    night.check()
    targets = set()
    for engine in engines:
        paths = {path for _, _, path in delivery.outputs(engine.stack)}
        if not until or until == 'publish':
            if paths & targets:
                raise ValueError('同一晚的疊合有同名成品，請用 --stack 選擇要發佈的一組。')
            targets.update(paths)
    night.work.mkdir(parents=True, exist_ok=True)
    failed = False
    with directory_lock(night.work):
        for engine in engines:
            failed = run_stack(engine, until, scripts_only, redo, keep_work) or failed
    return int(failed)


def status(value=None):
    values = [value] if value else discover_nights()
    print(f'剩餘磁碟 {size_text(shutil.disk_usage(config.ROOT).free)}。')
    failed = False
    for value in values:
        try:
            night = Night(value)
            for name in night.stacks:
                engine = Engine(night.stack(name))
                engine.state = load_state(engine)
                rows = states(engine, stage_fingerprints(engine))
                print(f'\n{night.label}／{name}')
                for stage, state in rows.items():
                    print(f'  {stage:<12} {state}')
                if 'FAIL' in rows.values():
                    print(f'  FAIL 請核對 {engine.stack.stacks_dir} 的報告與 {engine.stack.logs} 的紀錄。')
                    failed = True
                next_step = next((stage for stage, state in rows.items() if state in {'partial', 'stale', 'todo'}), None)
                if next_step:
                    redo = ' --redo stack' if delivery.collisions(engine.stack) else ''
                    print(f'  下一步 {next_step}，執行 python -m telescopes.backyard run {shlex.quote(night.label)} --stack {name}{redo}。')
                elif 'FAIL' not in rows.values():
                    print('  已發佈。')
        except (OSError, ValueError) as exc:
            print(f'{value}：STOP {exc}')
            failed = True
    return int(failed)
