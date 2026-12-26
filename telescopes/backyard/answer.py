"""將題號對應到草稿欄位，填答後重新執行檢查。"""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from .rigs import CAMERAS, FILTERS, RIGS

from . import limits, report
from .manifest import load_plan, locked_ingest, write_text
from .review import review, set_filenames, valid_night
from .targets import normalize_name


def apply_option(draft, group, question, answer, date, owners):
    code, gid = question['code'], group['id']
    key, _, reason = answer.partition(':')
    reason = reason.strip()
    options = question.get('options', ())
    choices = {chr(97 + i): option for i, option in enumerate(options)}
    options_by_action = {option['action']: option for option in options}
    option = choices.get(key.casefold()) or options_by_action.get(key.casefold())
    if option is None:
        raise ValueError(f'{question["id"]} 請用題目的選項代號：{"、".join(choices)}。')
    path = ('MASTERS', f'master_{gid}', 'calibrate_with') if code == 'flat_bias' else ('LIGHTSETS', gid, 'dark')
    action = option['action']
    if action == 'exclude':
        exclude_group(draft, group, reason or question['reason'], date)
    elif action == 'capture':
        draft.set(path, report.FILL, date)
        return False
    elif action == 'omit':
        draft.set(path, None, date)
    elif action == 'specify':
        reference = Path(reason).expanduser().resolve() if reason else None
        if not reference or not reference.is_file():
            raise ValueError(f'{question["id"]} 請用 {key}:<主暗場 FITS 路徑> 指定可讀的檔案。')
        mid = f'master_specified_{gid}'
        draft.set(('MASTERS', mid), dict(kind='dark', path=str(reference)), date)
        draft.set(path, mid, date)
    else:
        reference = option['reference']
        base = option['base']
        masters = draft.data['MASTERS']
        if base not in masters:
            origin = dict(kind=reference['kind'])
            if reference['source'] == 'library':
                origin['path'] = reference['path']
            else:
                base_gid = reference['group']
                origin['frames'] = base_gid
                if owners[base_gid] is not draft:
                    origin['source_manifest'] = owners[base_gid].path.name
            draft.set(('MASTERS', base), origin, date)
        mid = f'master_synth_{gid}'
        draft.set(('MASTERS', mid, 'kind'), 'flatdark' if code == 'flat_bias' else 'dark', date)
        draft.set(('MASTERS', mid, 'synth'), dict(base=base, add_adu=int(option['add_adu']),
                                                  reason=reason or option['description']), date)
        draft.set(path, mid, date)
    return True


def exclude_group(draft, group, reason, date):
    gid = group['id']
    settings = draft.data['SETS'][gid]
    names = set_filenames(settings, group)
    draft.set(('SETS', gid, 'exclude'), {name: reason for name in sorted(names.values())}, date)
    values = {'review': '排除整組', 'binning': group['named_bins'], 'kind': group['kind']}
    for field, replacement in values.items():
        if settings.get(field) == report.FILL:
            draft.set(('SETS', gid, field), replacement, date)
    kind = settings.get('kind')
    if kind is None:
        draft.data['SETS'].pop(gid)
    elif settings.get('dir') == report.FILL:
        draft.set(('SETS', gid, 'dir'), report.DESTINATIONS.get(kind, 'Lights/未辨識/'), date)
    draft.data['LIGHTSETS'].pop(gid, None)
    draft.data['MASTERS'].pop(f'master_{gid}', None)
    for name, stack in list(draft.data['STACKS'].items()):
        if gid not in stack['lightsets']:
            continue
        remain = [item for item in stack['lightsets'] if item != gid]
        if remain:
            draft.set(('STACKS', name, 'lightsets'), remain, date)
        else:
            del draft.data['STACKS'][name]


def set_rig(draft, value, date):
    if value not in RIGS:
        raise ValueError(f'器材名稱輸入有誤。可用：{"、".join(RIGS)}。')
    draft.set(('RIG',), value, date)
    for name in draft.data['STACKS']:
        draft.set(('STACKS', name, 'rig'), value, date)
    camera = RIGS[value]['camera']
    for gid, settings in draft.data['SETS'].items():
        if settings['camera'] == report.FILL:
            draft.set(('SETS', gid, 'camera'), camera, date)
            unused = ('iso',) if CAMERAS[camera]['cooled'] else ('gain', 'offset', 'temp_set_c')
            for field in unused:
                settings.pop(field, None)


def set_target(draft, gid, target, date):
    draft.set(('SETS', gid, 'dir'), f'Lights/{target}/', date)
    for name, stack in draft.data['STACKS'].items():
        if gid in stack['lightsets']:
            draft.set(('STACKS', name, 'target'), target, date)


def apply_answer(draft, group, question, value, date, owners):
    code, gid = question['code'], group['id']
    settings = draft.data['SETS'][gid]
    if code == 'filter':
        if value not in FILTERS:
            raise ValueError(f'濾鏡名稱輸入有誤：{value}。可用名稱：{"、".join(FILTERS)}。')
        draft.set(('SETS', gid, 'filter'), value, date)
        if gid in draft.data['LIGHTSETS']:
            draft.set(('LIGHTSETS', gid, 'filter'), value, date)
    elif code == 'site':
        draft.set(('SITE',), value, date)
    elif code == 'night':
        if not valid_night(value):
            raise ValueError('拍攝晚請填有效的台灣當地 YYMMDD，例如 261130。')
        draft.set(('NIGHT',), value, date)
        for name in draft.data['SETS']:
            draft.set(('SETS', name, 'night'), value, date)
    elif code == 'rig' or code == 'camera' and value in RIGS:
        set_rig(draft, value, date)
    elif code == 'camera':
        if value not in CAMERAS:
            raise ValueError(f'相機名稱輸入有誤。可用相機：{"、".join(CAMERAS)}，也可直接填器材組合。')
        draft.set(('SETS', gid, 'camera'), value, date)
        matches = [name for name, rig in RIGS.items() if rig['camera'] == value]
        if len(matches) == 1:
            set_rig(draft, matches[0], date)
    elif code == 'target':
        if settings['kind'] not in ('light', report.FILL):
            return True
        options = {report.option_label(i): option['name'] for i, option in enumerate(question.get('options', ()))}
        label, separator, custom = value.partition(':')
        name = custom if separator and label.casefold() in {'custom', '自訂'} else options.get(value.casefold(), value)
        set_target(draft, gid, normalize_name(name), date)
    elif code == 'kind':
        labels = {label: kind for kind, label in report.LABELS.items()}
        kind = labels.get(value, value)
        if kind not in report.LABELS:
            raise ValueError(f'影像類型輸入有誤。可用：{"、".join(report.LABELS.values())}。')
        draft.set(('SETS', gid, 'kind'), kind, date)
        if kind in report.DESTINATIONS:
            draft.set(('SETS', gid, 'dir'), report.DESTINATIONS[kind], date)
            master = dict(frames=gid, kind=kind)
            if kind == 'flat':
                master['calibrate_with'] = report.FILL
            draft.set(('MASTERS', f'master_{gid}'), master, date)
            draft.data['LIGHTSETS'].pop(gid, None)
            for name, stack in list(draft.data['STACKS'].items()):
                if stack['lightsets'] == [gid]:
                    del draft.data['STACKS'][name]
        else:
            draft.data['MASTERS'].pop(f'master_{gid}', None)
            if gid not in draft.data['LIGHTSETS']:
                draft.set(('LIGHTSETS', gid), dict(frames=gid, filter=settings.get('filter', report.FILL),
                                                  dark=report.FILL, flat=report.FILL), date)
                draft.set(('STACKS', f'stack_{gid}'), dict(rig=draft.data['RIG'], target=report.FILL,
                                                          lightsets=[gid], recipe='auto'), date)
            if group['target']:
                set_target(draft, gid, group['target'], date)
    elif code == 'setpoint':
        try:
            temperature = float(value.replace('−', '-'))
        except ValueError as exc:
            raise ValueError('冷卻設定請填攝氏度數字，例如 -10，並確認負號。') from exc
        if not -273.15 <= temperature < 100:
            raise ValueError('冷卻設定的攝氏度超出範圍，請核對單位與正負號。')
        draft.set(('SETS', gid, 'temp_set_c'), temperature, date)
    elif code in {'dark', 'flat_bias'}:
        return apply_option(draft, group, question, value, date, owners)
    elif code == 'flat':
        master = value if value.startswith('master_') else f'master_{value}'
        if master in draft.data['MASTERS'] and draft.data['MASTERS'][master].get('kind') == 'flat':
            draft.set(('LIGHTSETS', gid, 'flat'), master, date)
        else:
            night, separator, remaining = value.partition('|')
            path, separator2, reason = remaining.partition('|')
            if not (separator and separator2 and valid_night(night) and path and reason.strip()
                    and Path(path).expanduser().is_file()):
                raise ValueError('請填本草稿的平場主檔編號，或用 YYMMDD|FITS 路徑|借用原因 指定其他拍攝晚。')
            mid = f'master_borrowed_{gid}'
            draft.set(('MASTERS', mid), dict(kind='flat', path=str(Path(path).expanduser().resolve()),
                                             borrowed_from=night, borrowed_id=Path(path).stem, reason=reason.strip()), date)
            draft.set(('LIGHTSETS', gid, 'flat'), mid, date)
    else:
        command, _, reason = value.partition(':')
        if command.casefold() not in {'exclude', '排除'}:
            raise ValueError(f'{question["id"]} 請用 exclude 或 exclude:原因 排除整組，逐張處理請編輯草稿。')
        exclude_group(draft, group, reason.strip() or question['reason'], date)
    return True


def answer(output, assignments):
    with locked_ingest(output) as output:
        plan, drafts, _ = load_plan(output)
        questions = {item['id']: item for item in plan['questions']}
        groups = {item['id']: item for item in plan['groups']}
        owners = {gid: draft for draft in drafts for gid in draft.data['SETS']}
        values = {}
        for expression in assignments:
            qid, separator, value = expression.partition('=')
            qid = qid.upper()
            value = value.strip()
            if not separator or qid not in questions or not value or report.FILL in value:
                raise ValueError(f'請用「題號=答案」，核對 questions.md 的編號與待填值：{expression}')
            if qid in values:
                raise ValueError(f'{qid} 收到兩個答案。')
            values[qid] = value
        today = datetime.now(timezone(timedelta(hours=limits.TAIWAN_UTC_OFFSET_H))).date().isoformat()
        answered = plan.setdefault('answers', {})
        changed, pending = [], []
        priority = {'night': 0, 'camera': 1, 'rig': 2, 'kind': 3, 'target': 4, 'filter': 5, 'site': 6}
        for qid in sorted(values, key=lambda key: (priority.get(questions[key]['code'], 7), key)):
            question = questions[qid]
            ready = [apply_answer(owners[gid], groups[gid], question, values[qid], today, owners)
                     for gid in question['groups'] if gid in owners and gid in owners[gid].data['SETS']]
            if all(ready):
                answered[qid] = dict(date=today, value=values[qid])
                changed.append(qid)
            else:
                answered.pop(qid, None)
                pending.append(qid)
        plan.setdefault('ingest_checks', plan['checks'])
        plan['checks'] = review(plan, drafts)
        for draft in drafts:
            rendered = draft.render()
            if rendered != draft.source:
                write_text(draft.path, rendered)
        write_text(output / 'check.md', report.checks_report(plan))
        write_text(output / 'questions.md', report.questions_report(plan))
        write_text(output / 'plan.json', json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        return changed, pending, [item for item in plan['checks'] if item['status'] == 'STOP']
