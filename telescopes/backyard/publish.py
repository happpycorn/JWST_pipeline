"""發佈經驗證的 FITS、逐幀表、報告與瀏覽圖。"""

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from .manifest import directory_lock, write_text
from .night import file_stamp, location, signature
from .verify import markdown


def outputs(stack):
    stacks = stack.stacks_dir
    for channel in stack.channels:
        stem = stack.out_stem(channel)
        yield channel, 'fits', stacks / f'{stem}.fits'
        yield channel, 'md', stacks / f'{stem}.md'
        yield channel, 'csv', stacks / f'{stem}_frames.csv'
        yield channel, 'jpg', stacks / 'preview' / f'{stem}.jpg'
    if stack.dual:
        yield 'HOO', 'jpg', stacks / 'preview' / f'{stack.night.name}_HOO_preview.jpg'


def collisions(stack):
    return [location(path) for _, _, path in outputs(stack) if path.exists() or path.is_symlink()]


def pending(stack):
    name = signature([stack.night.name, stack.name])[:20]
    return location(stack.stacks_dir / f'.pipe_publish_{name}')


def installed(row):
    stamp = file_stamp(location(Path(row['destination'])))
    return stamp is not None and stamp[1:] == row['stamp']


def recover(stack, fingerprint):
    """回復被中斷的安裝；若最後一個檔案已就位，可直接提交斷點。"""
    staging = pending(stack)
    if not staging.is_dir():
        return False
    journal = location(staging / 'pending.json')
    if journal.is_file():
        record = json.loads(journal.read_text(encoding='utf-8'))
        rows = record['files']
        if rows and all(installed(row) for row in rows):
            if record['fingerprint'] == fingerprint:
                return True
        else:
            for row in reversed(rows):
                dest = location(Path(row['destination']))
                if installed(row):
                    dest.unlink()
                if row['backup'] and (backup := location(Path(row['backup']))).is_file():
                    backup.replace(dest)
    shutil.rmtree(staging)
    return False


def finish(stack):
    staging = pending(stack)
    if staging.is_dir():
        with directory_lock(stack.target_dir):
            if staging.is_dir():
                shutil.rmtree(staging)


def stage_files(engine, preview, result):
    stack = engine.stack
    target = stack.target_dir
    staging = pending(stack)
    staging.mkdir()
    rows = []
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    for index, (channel, kind, dest) in enumerate(outputs(stack)):
        temp = staging / f'new_{index}'
        destination = location(dest)
        if kind == 'md':
            write_text(temp, markdown(engine, channel, result))
        else:
            if kind == 'fits':
                source = engine.linear(channel)
            elif kind == 'csv':
                source = engine.folder('qc') / f'{channel}_frames.csv'
            else:
                source = preview / f'{channel}.jpg'
            if not source.is_file():
                raise ValueError(f'缺少發佈檔案 {source}，請核對 {stack.logs} 中的 Siril 紀錄。')
            shutil.copyfile(source, temp)
        backup = None
        if destination.exists():
            backup = (dest.with_name(f'{dest.stem}.{stamp}.old.fits') if kind == 'fits'
                      else staging / f'previous_{index}')
            location(backup)
        rows.append(dict(temp=str(temp), destination=str(destination), backup=str(backup) if backup else None,
                         stamp=file_stamp(temp)[1:]))
    metadata = location(target / 'target.json')
    if not metadata.exists():
        temp = staging / 'target.json'
        write_text(temp, json.dumps(result['target'], ensure_ascii=False, indent=2) + '\n')
        rows.append(dict(temp=str(temp), destination=str(metadata), backup=None, stamp=file_stamp(temp)[1:]))
    return rows


def publish(engine, replace):
    stack = engine.stack
    result = engine.state['verify']['data']
    fingerprint = engine.state['publish']['fingerprint']
    target = stack.target_dir
    stacks = stack.stacks_dir
    target.mkdir(parents=True, exist_ok=True)
    stacks.mkdir(parents=True, exist_ok=True)
    location(stacks / 'preview').mkdir(exist_ok=True)
    with directory_lock(target):
        if not recover(stack, fingerprint):
            existing = collisions(stack)
            if existing and not replace:
                raise ValueError(f'成品已存在：{existing[0]}。確定要發佈新版時，請用 --redo stack。')
            preview = engine.preview()
            try:
                rows = stage_files(engine, preview, result)
                staging = pending(stack)
                write_text(staging / 'pending.json',
                           json.dumps(dict(fingerprint=fingerprint, files=rows), ensure_ascii=False) + '\n')
                for row in rows:
                    dest = Path(row['destination'])
                    if row['backup']:
                        dest.replace(Path(row['backup']))
                    Path(row['temp']).replace(dest)
            except (OSError, ValueError, KeyboardInterrupt):
                recover(stack, fingerprint)
                raise
    for _, _, path in outputs(stack):
        print(f'  發佈 {path}', flush=True)
    return dict(files=[file_stamp(path) for _, _, path in outputs(stack)], fail=result['fail'])
