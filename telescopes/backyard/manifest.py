"""讀寫盤點草稿的資料欄位，並保留欄位原有的註記。"""

import ast
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import config, report

TABLES = ('SETS', 'MASTERS', 'LIGHTSETS', 'STACKS')


def pairs(node):
    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values):
            yield ast.literal_eval(key), value
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict' and not node.args:
        for keyword in node.keywords:
            if keyword.arg is None:
                raise ValueError('night.py 裡的 dict 請逐欄填寫。')
            yield keyword.arg, keyword.value
    else:
        raise ValueError('night.py 的資料表須為字典。')


def read_value(node):
    if isinstance(node, (ast.Dict, ast.Call)):
        return {key: read_value(value) for key, value in pairs(node)}
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return read_value(node.left) / read_value(node.right)
    if isinstance(node, (ast.List, ast.Tuple)):
        values = [read_value(item) for item in node.elts]
        return tuple(values) if isinstance(node, ast.Tuple) else values
    return ast.literal_eval(node)


class Draft:
    def __init__(self, path):
        self.path = path
        self.source = path.read_text(encoding='utf-8')
        self.lines = self.source.splitlines(keepends=True)
        self.assignments = {}
        self.notes = {}
        self.overrides = {}
        try:
            module = ast.parse(self.source, filename=str(path))
            for assignment in module.body:
                if (not isinstance(assignment, ast.Assign) or len(assignment.targets) != 1
                        or not isinstance(assignment.targets[0], ast.Name)):
                    raise ValueError('請使用夜間草稿的欄位指派格式。')
                name = assignment.targets[0].id
                if name in self.assignments:
                    raise ValueError(f'欄位 {name} 重複。')
                self.assignments[name] = assignment
            self.data = {name: read_value(node.value) for name, node in self.assignments.items()}
            self.original = {name: read_value(node.value) for name, node in self.assignments.items()}
            if any(not isinstance(self.data.get(name), dict) for name in TABLES):
                raise ValueError('請確認 SETS、MASTERS、LIGHTSETS、STACKS 四個資料表。')
            for name, node in self.assignments.items():
                self.collect_notes((name,), node.value)
        except (SyntaxError, ValueError, TypeError, ArithmeticError) as exc:
            raise ValueError(f'{path.name} 格式有誤，請確認待填值、引號與逗號（{exc}）。') from exc

    def collect_notes(self, path, node):
        tail = self.lines[node.end_lineno - 1].encode('utf-8')[node.end_col_offset:].decode('utf-8')
        tail = tail.strip().removeprefix(',').strip()
        if tail.startswith('#'):
            self.notes[path] = tail.removeprefix('#').strip()
        if isinstance(node, (ast.Dict, ast.Call)):
            for key, child in pairs(node):
                self.collect_notes((*path, key), child)

    def set(self, path, value, date):
        parent = self.data
        for key in path[:-1]:
            parent = parent.setdefault(key, {})
        parent[path[-1]] = value
        self.overrides[path] = f'使用者回答（{date}）'

    def render(self):
        lines = self.lines[:]
        notes = self.notes | self.overrides
        for name, value in reversed(list(self.data.items())):
            edited = any(path[0] == name for path in self.overrides)
            if not edited and name in self.original and value == self.original[name]:
                continue
            if name in TABLES:
                row = [f'{name} = {{']
                for key, fields in value.items():
                    note = notes.get((name, key))
                    row.append(f'    {key!r}: dict(' + (f'  # {note}' if note else ''))
                    for field, val in fields.items():
                        note = notes.get((name, key, field))
                        if field == 'synth' and isinstance(val, dict):
                            row.append('        synth=dict(')
                            row.extend(report.field_line(subkey, subvalue, indent='            ')
                                       for subkey, subvalue in val.items())
                            row.append('        ),' + (f'  # {note}' if note else ''))
                        elif field == 'exclude' and isinstance(val, dict) and val:
                            row.append('        exclude={')
                            row.extend(f'            {filename!r}: {reason!r},' for filename, reason in val.items())
                            row.append('        },' + (f'  # {note}' if note else ''))
                        else:
                            row.append(report.field_line(field, val, note))
                    row.append('    ),')
                row.append('}')
                replacement = '\n'.join(row) + '\n'
            else:
                replacement = f'{name} = {report.render_value(value)}'
                if note := notes.get((name,)):
                    replacement += f'  # {note}'
                replacement += '\n'
            if node := self.assignments.get(name):
                lines[node.lineno - 1:node.end_lineno] = [replacement]
            else:
                lines.extend(['\n', replacement])
        return ''.join(lines)


def placeholders(value, prefix=()):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from placeholders(child, (*prefix, key))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from placeholders(child, (*prefix, index))
    elif isinstance(value, str) and report.FILL in value:
        yield '.'.join(map(str, prefix))


def load_plan(output):
    output = output.expanduser().resolve()
    if output.parent != (config.WORK / 'ingest').resolve():
        raise ValueError(f'請指定 {config.WORK / "ingest"} 底下的一次盤點資料夾。')
    plan = json.loads((output / 'plan.json').read_text(encoding='utf-8'))
    drafts = []
    for name in plan['drafts']:
        path = output / name
        if path.parent != output or path.is_symlink() or path.suffix != '.py':
            raise ValueError('盤點草稿路徑有誤，請重新盤點。')
        drafts.append(Draft(path))
    return plan, drafts, output


@contextmanager
def locked_ingest(output):
    output = output.expanduser().resolve()
    if output.parent != (config.WORK / 'ingest').resolve() or not output.is_dir():
        raise ValueError('請指定 Work/ingest 內已完成盤點的資料夾。')
    # 鎖定目錄本身，dry-run 也能與寫入草稿的指令同步。
    with directory_lock(output):
        yield output


@contextmanager
def directory_lock(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def write_text(path, source):
    with NamedTemporaryFile(dir=path.parent, prefix='.pipe_', delete=False, mode='w', encoding='utf-8') as stream:
        stream.write(source)
        scratch = Path(stream.name)
    try:
        scratch.replace(path)
    finally:
        scratch.unlink(missing_ok=True)
