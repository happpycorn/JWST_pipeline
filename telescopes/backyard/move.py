"""預檢並記錄可反向執行的原始影像搬移（依目標直放頂層、共用校正檔以 APFS clone 分發）。"""

from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import errno
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import shutil
from stat import S_IMODE
import subprocess
import sys
from uuid import uuid4

from . import config
from .manifest import directory_lock, load_plan, locked_ingest, write_text
from .review import review, set_filenames, valid_set_dir
from .targets import normalize_name

SKIP_ROOT = set(config.RESERVED_DIRS)


def now():
    return datetime.now(timezone.utc).isoformat()


def present(path):
    return path.exists() or path.is_symlink()


def digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'請確認是否為一般檔案，無法搬移或比對：{path}')
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def existing_parent(path):
    while not present(path):
        path = path.parent
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f'搬移目的地的上層不是一般資料夾：{path}')
    return path


def check_device(source, destination):
    if source.stat().st_dev != existing_parent(destination.parent).stat().st_dev:
        raise ValueError(f'跨磁碟無法用 os.rename 搬移，請自行處理：{source} → {destination}')


def artifact(kind, source, destination, **details):
    return dict(kind=kind, source=str(source), destination=str(destination), **details)


def inside_target_raw(path):
    try:
        rel = path.relative_to(config.ROOT)
    except ValueError:
        return False
    return len(rel.parts) >= 2 and rel.parts[0].casefold() not in config.RESERVED_DIRS and rel.parts[1] == 'Raw'


def light_target_map(draft):
    """回傳每個 light SET 對應的標準化目標名稱。"""
    data = draft.data
    mapping = {}
    for stack in data['STACKS'].values():
        target = normalize_name(stack.get('target', ''))
        for lid in stack.get('lightsets', ()):
            light = data['LIGHTSETS'].get(lid)
            if light and (sid := light.get('frames')) in data['SETS']:
                mapping.setdefault(sid, target)
    for sid, settings in data['SETS'].items():
        if settings.get('kind') == 'light' and sid not in mapping:
            folder = settings.get('dir', '').rstrip('/')
            parts = folder.split('/')
            if len(parts) == 2 and parts[0] == 'Lights':
                mapping[sid] = normalize_name(parts[1])
    return mapping


def draft_targets(draft):
    """回傳這份草稿涵蓋的有序目標清單（至少一個，且不得撞系統保留目錄）。"""
    ordered = []
    for stack in draft.data['STACKS'].values():
        target = normalize_name(stack.get('target', ''))
        if target not in ordered:
            ordered.append(target)
    for target in light_target_map(draft).values():
        if target not in ordered:
            ordered.append(target)
    if not ordered:
        raise ValueError(f'{draft.path.name} 找不到可歸屬的目標，請在 STACKS 或 Lights/<目標>/ 填寫目標名稱。')
    for target in ordered:
        if target.casefold() in config.RESERVED_DIRS:
            raise ValueError(f'目標名稱不可使用系統保留資料夾：{target}。')
    return ordered


def filter_draft_data(data, light_map, target, is_primary, dest_root, primary_roots):
    """取出單一目標的自足夜間 manifest 資料（只含該目標光場與相依校正檔）。"""
    stacks = {
        sid: deepcopy(stack)
        for sid, stack in data['STACKS'].items()
        if normalize_name(stack.get('target', '')) == target
    }
    used_lids = {lid for stack in stacks.values() for lid in stack.get('lightsets', ())}
    for lid, light in data['LIGHTSETS'].items():
        if light_map.get(light.get('frames')) == target:
            used_lids.add(lid)
    lightsets = {lid: deepcopy(data['LIGHTSETS'][lid]) for lid in data['LIGHTSETS'] if lid in used_lids}

    needed_masters = set()
    for light in lightsets.values():
        for field in ('dark', 'flat'):
            if mid := light.get(field):
                needed_masters.add(mid)
    for stack in stacks.values():
        if mid := stack.get('flat'):
            needed_masters.add(mid)
    queue = list(needed_masters)
    while queue:
        mid = queue.pop()
        master = data['MASTERS'].get(mid)
        if not master:
            continue
        deps = []
        if isinstance(master.get('synth'), dict) and master['synth'].get('base'):
            deps.append(master['synth']['base'])
        if master.get('calibrate_with'):
            deps.append(master['calibrate_with'])
        for dep in deps:
            if dep not in needed_masters:
                needed_masters.add(dep)
                queue.append(dep)

    masters = {}
    for mid, master in data['MASTERS'].items():
        if mid not in needed_masters:
            continue
        entry = deepcopy(master)
        if source_manifest := entry.get('source_manifest'):
            other_name = Path(source_manifest).name
            if other_name in primary_roots:
                entry['source_manifest'] = os.path.relpath(primary_roots[other_name] / 'night.py', dest_root)
        masters[mid] = entry

    referenced_sets = {light.get('frames') for light in lightsets.values()}
    referenced_sets.update(master.get('frames') for master in masters.values() if master.get('frames'))
    all_referenced_nonlight = set()
    for light in data['LIGHTSETS'].values():
        for field in ('dark', 'flat'):
            mid = light.get(field)
            if mid in data['MASTERS'] and data['MASTERS'][mid].get('frames'):
                all_referenced_nonlight.add(data['MASTERS'][mid]['frames'])
    for master in data['MASTERS'].values():
        if isinstance(master.get('synth'), dict) and (base := master['synth'].get('base')) in data['MASTERS']:
            if data['MASTERS'][base].get('frames'):
                all_referenced_nonlight.add(data['MASTERS'][base]['frames'])
        if (cal := master.get('calibrate_with')) in data['MASTERS']:
            if data['MASTERS'][cal].get('frames'):
                all_referenced_nonlight.add(data['MASTERS'][cal]['frames'])

    sets = {}
    for sid, settings in data['SETS'].items():
        kind = settings.get('kind')
        if kind == 'light':
            if light_map.get(sid) == target:
                sets[sid] = deepcopy(settings)
        elif sid in referenced_sets or (is_primary and sid not in all_referenced_nonlight):
            sets[sid] = deepcopy(settings)

    filtered = deepcopy(data)
    filtered['SETS'] = sets
    filtered['MASTERS'] = masters
    filtered['LIGHTSETS'] = lightsets
    filtered['STACKS'] = stacks
    return filtered


def render_filtered(draft, filtered):
    original_data = draft.data
    try:
        draft.data = filtered
        return draft.render()
    finally:
        draft.data = original_data


def folder_changes(source, files, roots, batch):
    if not source.is_dir():
        return [], {}, []
    departing = {Path(entry['source']): Path(entry['destination']) for entry in files if entry['kind'] == 'file'}
    candidates = defaultdict(list)
    for origin, destination in departing.items():
        for parent in origin.parents:
            if not parent.is_relative_to(source):
                break
            candidates[parent].append(destination.parent)
    remove, redirects, stash = [], {}, []
    for folder in sorted(candidates, key=lambda path: (-len(path.parts), str(path))):
        if folder.is_symlink() or not folder.is_dir():
            continue
        entries = list(folder.iterdir())
        if any(path not in departing and path not in redirects and
               (path.name != '.DS_Store' or not path.is_file() or path.is_symlink()) for path in entries):
            continue
        for origin in entries:
            if origin.name == '.DS_Store':
                destination = config.WORK / '.move_records' / batch / f'ds_{len(stash) + 1:04d}'
                check_device(origin, destination)
                stash.append(artifact('metadata', origin, destination, sha256=digest(origin)))
                departing[origin] = destination
        redirect = Path(os.path.commonpath(roots if folder == source else candidates[folder]))
        redirects[folder] = redirect
        remove.append(dict(kind='rmdir', source=str(folder), destination=str(redirect),
                           mode=S_IMODE(folder.stat().st_mode)))
    return remove, redirects, stash


def links_to_retarget(redirects):
    if not redirects:
        return []
    canonical = {source.resolve(): destination for source, destination in redirects.items()}
    changes = []

    def walk_error(error):
        raise error

    for current, folders, names in os.walk(config.ROOT, onerror=walk_error, followlinks=False):
        parent = Path(current)
        if parent == config.ROOT:
            folders[:] = [name for name in folders if name.casefold() not in SKIP_ROOT]
            names = [name for name in names if name.casefold() not in SKIP_ROOT]
        folders[:] = sorted(name for name in folders if name != '.git')
        for name in sorted([*folders, *names]):
            path = parent / name
            if not path.is_symlink():
                continue
            original = os.readlink(path)
            try:
                old_target = path.resolve()
            except (OSError, RuntimeError):
                continue
            if destination := canonical.get(old_target):
                replacement = str(destination) if Path(original).is_absolute() else os.path.relpath(destination, parent)
                changes.append(dict(kind='symlink', path=str(path), old=original, new=replacement,
                                    source=str(old_target), destination=str(destination)))
    return changes


def plan_moves(plan, drafts, batch):
    groups = {group['id']: group for group in plan['groups']}
    source = Path(plan['source'])
    destinations, origins, primary_roots_list = set(), set(), []
    primary_files, clone_files, manifests, contents = [], [], [], {}
    primary_dest = {}
    retained = [*plan['non_astronomy'], *plan['unreadable'], *(item['path'] for item in plan['derived_fits'])]
    assigned = {gid for draft in drafts for gid in draft.data['SETS']}
    unused = defaultdict(list)
    for gid in sorted(groups.keys() - assigned):
        owner = plan.get('group_drafts', {}).get(gid)
        if owner not in {draft.path.name for draft in drafts}:
            if len(drafts) != 1:
                raise ValueError(f'無法判斷未使用的 {gid} 應歸在哪一晚，請保留 SETS 並用 exclude 註記。')
            owner = drafts[0].path.name
        unused[owner].append(groups[gid])

    targets_by_draft = {draft.path.name: draft_targets(draft) for draft in drafts}
    primary_roots = {
        draft.path.name: config.ROOT / targets_by_draft[draft.path.name][0] / 'Raw' / f'{draft.data["NIGHT"]}_{draft.data["RIG"]}'
        for draft in drafts
    }

    def check_destination(path):
        if path in destinations:
            raise ValueError(f'同批有多個來源要搬到同一路徑，請核對 SETS.dir 與檔名：{path}')
        destinations.add(path)
        for parent in path.parents:
            if parent == config.ROOT or not parent.is_relative_to(config.ROOT):
                break
            if present(parent):
                if parent.is_symlink() or not parent.is_dir():
                    raise ValueError(f'搬移目的地的上層不是一般資料夾：{parent}')

    def add_file(origin, destination):
        source_ok = origin == source if source.is_file() else origin.is_relative_to(source)
        if origin in origins or not source_ok or inside_target_raw(origin) or origin.is_symlink():
            raise ValueError(f'來源路徑不合法、重複或是捷徑，請盤點原始檔：{origin}')
        origins.add(origin)
        check_destination(destination)
        signature = digest(origin)
        kind = 'file'
        if present(destination):
            if digest(destination) != signature:
                raise ValueError(f'目的地同名檔的內容不同，拒絕覆寫：{origin} → {destination}')
            kind = 'duplicate'
            retained.append(str(origin))
        else:
            check_device(origin, destination)
        primary_files.append(artifact(kind, origin, destination, sha256=signature))
        primary_dest[origin] = (destination, signature)

    def add_clone(origin, destination):
        if origin not in primary_dest:
            raise ValueError(f'找不到共用校正檔的主目的路徑：{origin}')
        source_dest, signature = primary_dest[origin]
        check_destination(destination)
        if present(destination):
            if digest(destination) != signature:
                raise ValueError(f'目的地同名檔的內容不同，拒絕覆寫：{source_dest} → {destination}')
            clone_files.append(artifact('duplicate', source_dest, destination, sha256=signature))
            return
        clone_files.append(artifact('clone', source_dest, destination, sha256=signature))

    for draft in drafts:
        night_name = f'{draft.data["NIGHT"]}_{draft.data["RIG"]}'
        light_map = light_target_map(draft)
        targets = targets_by_draft[draft.path.name]
        primary_root = primary_roots[draft.path.name]
        primary_roots_list.append(primary_root)

        # 第一階段：搬移所有光場到各自目標，共用非光場與未歸類檔先搬到主目標。
        for sid, settings in draft.data['SETS'].items():
            group = groups[sid]
            if not valid_set_dir(settings['kind'], settings['dir']):
                raise ValueError(f'{sid} 的 SETS.dir 有誤，請使用該類型的合法搬移位置。')
            if settings['kind'] == 'light':
                owner = light_map[sid]
                dest_root = config.ROOT / owner / 'Raw' / night_name
                for path, name in sorted(set_filenames(settings, group).items()):
                    add_file(Path(path), dest_root / settings['dir'] / name)
            else:
                for path, name in sorted(set_filenames(settings, group).items()):
                    add_file(Path(path), primary_root / settings['dir'] / name)
        for group in unused[draft.path.name]:
            for frame in group['frames']:
                origin = Path(frame['path'])
                add_file(origin, primary_root / 'Unsorted' / origin.name)

        # 第二階段：多目標夜晚把共用校正檔以 clone 分發給次要目標，並替每個目標產生自足 night.py。
        for idx, target in enumerate(targets):
            is_primary = idx == 0
            dest_root = config.ROOT / target / 'Raw' / night_name
            filtered = filter_draft_data(draft.data, light_map, target, is_primary, dest_root, primary_roots)
            if not is_primary:
                for sid, settings in filtered['SETS'].items():
                    if settings['kind'] == 'light':
                        continue
                    group = groups[sid]
                    for path, name in sorted(set_filenames(settings, group).items()):
                        add_clone(Path(path), dest_root / settings['dir'] / name)
            destination = dest_root / 'night.py'
            check_destination(destination)
            content = render_filtered(draft, filtered)
            signature = sha256(content.encode('utf-8')).hexdigest()
            kind = 'manifest'
            if present(destination):
                if digest(destination) != signature:
                    raise ValueError(f'目的地已有內容不同的 night.py，拒絕覆寫：{destination}')
                kind = 'existing_manifest'
            else:
                contents[str(destination)] = content
            manifests.append(artifact(kind, draft.path, destination, sha256=signature))

    move_files = [*primary_files, *clone_files]
    if not primary_files:
        raise ValueError('盤點沒有可搬移的原始影像。')
    removed, redirects, stash = folder_changes(source, primary_files, primary_roots_list, batch)
    stashed = {entry['source'] for entry in stash}
    redirects.update({Path(entry['source']): Path(entry['destination']) for entry in primary_files if entry['kind'] == 'file'})
    links = links_to_retarget(redirects)
    changed = [entry for entry in [*move_files, *manifests, *stash]
               if entry['kind'] not in {'duplicate', 'existing_manifest'}]
    mkdirs = set()
    for entry in changed:
        parent = Path(entry['destination']).parent
        while parent != config.ROOT and parent.is_relative_to(config.ROOT) and not present(parent):
            mkdirs.add(parent)
            parent = parent.parent
    directories = [dict(kind='mkdir', destination=str(path)) for path in sorted(mkdirs, key=lambda p: (len(p.parts), str(p)))]
    return [*directories, *move_files, *manifests, *stash, *removed, *links], contents, sorted(set(retained) - stashed)


def journal(stream, batch, event, **details):
    record = dict(batch=batch, utc=now(), event=event, **details)
    if event == 'operation' and 'source' in details and 'destination' in details:
        record['route'] = f'{details["source"]} → {details["destination"]}'
    stream.write(json.dumps(record, ensure_ascii=False) + '\n')


def flush(stream):
    stream.flush()
    os.fsync(stream.fileno())


def print_plan(batch, operations, retained, dry_run):
    print(f'{"預演" if dry_run else "批次"} {batch}，搬移計畫（時間以 UTC 記錄）。')
    for entry in operations:
        kind = entry['kind']
        if kind in {'file', 'clone', 'metadata', 'manifest', 'duplicate', 'existing_manifest'}:
            label = {'manifest': '寫入草稿', 'duplicate': '同名同內容，來源保留', 'existing_manifest': '沿用相同草稿',
                     'file': '搬移', 'clone': '複製共用校正檔', 'metadata': '暫存 .DS_Store'}[kind]
            print(f'{label} {entry["source"]} → {entry["destination"]}')
        elif kind == 'symlink':
            print(f'改指捷徑 {entry["path"]}，{entry["old"]} → {entry["new"]}')
        elif kind == 'rmdir':
            print(f'移除空資料夾 {entry["source"]}')
    for path in retained:
        print(f'留在原處 {path}')


def rename(source, destination):
    if present(destination):
        raise ValueError(f'目的地已出現，拒絕覆寫：{destination}')
    try:
        os.rename(source, destination)
    except OSError as exc:
        if exc.errno == errno.EXDEV:
            raise ValueError(f'跨磁碟無法搬移，請自行處理：{source} → {destination}') from exc
        raise


def clone_file(source, destination):
    if present(destination):
        raise ValueError(f'目的地已出現，拒絕覆寫：{destination}')
    if sys.platform == 'darwin':
        result = subprocess.run(['/bin/cp', '-c', str(source), str(destination)], check=False)
        if result.returncode == 0:
            return
    shutil.copy2(str(source), str(destination))


def retarget(path, old, new):
    if not path.is_symlink() or os.readlink(path) != old:
        raise ValueError(f'捷徑已更新，請先確認目前指向：{path}')
    temporary = path.with_name(f'.pipe_link_{uuid4().hex}')
    temporary.symlink_to(new)
    try:
        os.rename(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def execute(operations, contents):
    for entry in operations:
        kind = entry['kind']
        target = Path(entry['destination'])
        if kind == 'mkdir':
            target.mkdir()
        elif kind in {'file', 'metadata'}:
            origin = Path(entry['source'])
            rename(origin, target)
        elif kind == 'clone':
            clone_file(Path(entry['source']), target)
        elif kind == 'manifest':
            if present(target):
                raise ValueError(f'目的地已出現，拒絕覆寫：{target}')
            write_text(target, contents[str(target)])
        elif kind == 'rmdir':
            Path(entry['source']).rmdir()
        elif kind == 'symlink':
            retarget(Path(entry['path']), entry['old'], entry['new'])


def undo_operations(operations):
    pending = []
    for entry in reversed(operations):
        kind = entry['kind']
        target = Path(entry['destination'])
        if kind in {'file', 'metadata'}:
            origin = Path(entry['source'])
            if present(origin):
                if present(target) or digest(origin) != entry['sha256']:
                    raise ValueError(f'原位已有檔案或原檔已變更，拒絕覆寫：{origin}')
                continue
            if not present(target) or digest(target) != entry['sha256']:
                raise ValueError(f'搬後檔案遺失或內容已變，請核對：{target}')
            check_device(target, origin)
        elif kind == 'clone':
            if present(target) and digest(target) != entry['sha256']:
                raise ValueError(f'複製檔已變更，拒絕刪除：{target}')
        elif kind == 'manifest' and present(target) and digest(target) != entry['sha256']:
            raise ValueError(f'正式 night.py 已修改，請先處理：{target}')
        elif kind == 'symlink':
            link = Path(entry['path'])
            if not link.is_symlink() or os.readlink(link) not in {entry['old'], entry['new']}:
                raise ValueError(f'捷徑已變更，請核對：{link}')
        elif kind == 'rmdir':
            folder = Path(entry['source'])
            if present(folder) and (folder.is_symlink() or not folder.is_dir()):
                raise ValueError(f'原資料夾位置已有其他項目：{folder}')
        pending.append(entry)

    for entry in pending:
        kind = entry['kind']
        target = Path(entry['destination'])
        if kind in {'file', 'metadata'}:
            rename(target, Path(entry['source']))
        elif kind == 'clone':
            target.unlink(missing_ok=True)
        elif kind == 'manifest':
            target.unlink(missing_ok=True)
        elif kind == 'rmdir':
            folder = Path(entry['source'])
            if not folder.exists():
                folder.mkdir(mode=entry['mode'])
        elif kind == 'symlink':
            link = Path(entry['path'])
            if os.readlink(link) == entry['new']:
                retarget(link, entry['new'], entry['old'])
        elif kind == 'mkdir' and target.is_dir() and not target.is_symlink() and not any(target.iterdir()):
            target.rmdir()


def verify_ready(plan, drafts):
    unresolved = [f'{item["id"]} {item["message"]}' for item in review(plan, drafts) if item['status'] == 'STOP']
    if unresolved:
        raise ValueError('還有待填欄位或未放行的 STOP。\n' + '\n'.join(f'STOP {item}' for item in unresolved))


def move(output, *, dry_run=False):
    with locked_ingest(output) as output:
        plan, drafts, _ = load_plan(output)
        verify_ready(plan, drafts)
        batch = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:8]
        if dry_run:
            operations, _, retained = plan_moves(plan, drafts, batch)
            print_plan(batch, operations, retained, True)
            return None
        if config.WORK.is_symlink():
            raise ValueError(f'Work 不能是捷徑：{config.WORK}')
        config.WORK.mkdir(exist_ok=True)
        with directory_lock(config.WORK):
            operations, contents, retained = plan_moves(plan, drafts, batch)
            return run_move(batch, output, operations, contents, retained)


def run_move(batch, output, operations, contents, retained):
    path = config.MOVE_LOG
    if path.is_symlink():
        raise ValueError(f'搬移紀錄不能是捷徑：{path}')
    with path.open('a', encoding='utf-8') as stream:
        journal(stream, batch, 'plan', ingest=str(output))
        for entry in operations:
            journal(stream, batch, 'operation', **entry)
        journal(stream, batch, 'ready')
        flush(stream)
        print_plan(batch, operations, retained, False)
        try:
            execute(operations, contents)
        except (OSError, ValueError) as exc:
            journal(stream, batch, 'failed', message=str(exc))
            try:
                undo_operations(operations)
            except (OSError, ValueError) as rollback:
                flush(stream)
                raise ValueError(f'{exc}\n批次 {batch} 尚未還原，請保留紀錄。{rollback}') from rollback
            journal(stream, batch, 'rolled_back')
            flush(stream)
            raise ValueError(f'{exc}\n批次 {batch} 已還原。') from exc
        journal(stream, batch, 'complete')
        flush(stream)
    print(f'搬移完成 {batch}，紀錄 {path}。')
    return batch


def unmove(batch):
    path = config.MOVE_LOG
    if config.WORK.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError(f'找不到一般檔案的搬移紀錄：{path}')
    with directory_lock(config.WORK):
        with path.open('r+', encoding='utf-8') as stream:
            records = [json.loads(line) for line in stream if line.strip()]
            records = [record for record in records if record['batch'] == batch]
            events = {record['event'] for record in records}
            if 'ready' not in events:
                raise ValueError(f'找不到已記下完整計畫的批次 {batch}。')
            if events & {'unmoved', 'rolled_back'}:
                raise ValueError(f'批次 {batch} 已還原。')
            operations = [record for record in records if record['event'] == 'operation']
            undo_operations(operations)
            stream.seek(0, os.SEEK_END)
            journal(stream, batch, 'unmoved')
            flush(stream)
    restored = sum(entry['kind'] == 'file' for entry in operations)
    clones = sum(entry['kind'] == 'clone' for entry in operations)
    links = sum(entry['kind'] == 'symlink' for entry in operations)
    print(f'還原完成 {batch}，原始影像 {restored} 個、移除共用複製 {clones} 個、捷徑 {links} 個。')
